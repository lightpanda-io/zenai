//! A gateway: one URL and key in front of several model providers. Its config,
//! a JSON document whose shape the caller defines, names a `Route` per use;
//! `Gateway` fetches that config and turns a route into what
//! `provider.Client.init` or the decision pool takes.

const std = @import("std");
const http = @import("http.zig");
const json = @import("json.zig");
const retry = @import("retry.zig");
const provider = @import("provider.zig");
const Pool = @import("decisions/Pool.zig");

const log = std.log.scoped(.zenai);

/// Where one use of the gateway goes: a zenai provider or decision provider
/// name as the wire protocol, under `path` on the gateway.
pub const Route = struct {
    protocol: []const u8,
    path: []const u8,
    /// The model to send unless the caller names another, e.g. an alias the
    /// gateway maps; null is the protocol's default. What else the route
    /// serves is the gateway's to list.
    model: ?[]const u8 = null,
    /// The same use in other protocols, for a caller that must speak one of
    /// them.
    alternatives: []const Alternative = &.{},

    pub const Alternative = struct {
        protocol: []const u8,
        path: []const u8,
    };

    /// The route in `protocol`: this one, or an alternative with this
    /// route's model; null when the use isn't served in it.
    pub fn speaking(self: Route, protocol: []const u8) ?Route {
        if (std.mem.eql(u8, self.protocol, protocol)) return self;
        for (self.alternatives) |a| {
            if (std.mem.eql(u8, a.protocol, protocol)) return .{ .protocol = a.protocol, .path = a.path, .model = self.model };
        }
        return null;
    }
};

pub const RouteError = error{
    /// The route's protocol isn't one this version speaks at another URL.
    UnsupportedProtocol,
} || std.mem.Allocator.Error;

pub const ConfigError = error{
    /// Neither the gateway nor the cache has a config; the cause is logged.
    GatewayUnavailable,
} || std.mem.Allocator.Error;

pub const ConfigOptions = struct {
    /// Under the gateway's URL, fetched with a GET and the key as a bearer
    /// token.
    path: []const u8,
    /// The JSON cache file; null skips caching. A copy fetched from another
    /// URL or with other `extra_headers` is ignored.
    cache_path: ?[]const u8 = null,
    /// How long a cached copy is used without asking the gateway.
    ttl_ms: i64 = 6 * std.time.ms_per_hour,
    /// `request_timeout_ms` doesn't cover the connect; see `http.probeConnect`.
    connect_timeout_ms: u32 = 3_000,
    request_timeout_ms: u32 = 10_000,
    /// One attempt by default: the cache is the fallback.
    retry_policy: retry.RetryPolicy = .disabled,
    /// Borrowed, so the connection to the gateway stays pooled for the
    /// endpoints' clients; see `http.Transport.Options.http_client`.
    http_client: ?*std.http.Client = null,
};

pub const Gateway = struct {
    /// No trailing slash; paths start with one.
    url: []const u8,
    /// Sent as each protocol's own API key.
    key: [:0]const u8,
    /// Sent on every request, e.g. a client version header. Borrowed.
    extra_headers: []const std.http.Header = &.{},
    /// Response headers every endpoint keeps, e.g. the gateway's own error
    /// code. Borrowed.
    capture_headers: []const []const u8 = &.{},

    /// The gateway's config as `T`, allocated in `arena`: a cached copy
    /// younger than `ttl_ms`, else a fresh one (which refreshes the cache),
    /// else an older cached copy.
    pub fn config(self: Gateway, comptime T: type, io: std.Io, arena: std.mem.Allocator, options: ConfigOptions) ConfigError!T {
        const Cache = struct { fetched_ms: i64, url: []const u8, headers: []const std.http.Header, config: T };
        const url = try std.mem.concat(arena, u8, &.{ self.url, options.path });
        const now = std.Io.Clock.real.now(io).toMilliseconds();
        const cached: ?Cache = if (options.cache_path) |path| blk: {
            const c = json.readFile(Cache, io, arena, path, 1024 * 1024) orelse break :blk null;
            break :blk if (std.mem.eql(u8, c.url, url) and sameHeaders(c.headers, self.extra_headers)) c else null;
        } else null;
        if (cached) |c| if (now - c.fetched_ms <= options.ttl_ms) return c.config;

        const fresh = self.fetch(T, io, arena, url, options) catch |err| {
            if (cached) |c| {
                log.warn("gateway: config fetch from {s} failed ({t}); using the cached copy", .{ url, err });
                return c.config;
            }
            log.warn("gateway: config fetch from {s} failed ({t})", .{ url, err });
            return error.GatewayUnavailable;
        };
        if (options.cache_path) |path| {
            json.writeFileAtomic(io, path, Cache{ .fetched_ms = now, .url = url, .headers = self.extra_headers, .config = fresh }, .default_file) catch |err| {
                log.warn("gateway: config cache write to {s} failed ({t})", .{ path, err });
            };
        }
        return fresh;
    }

    /// The client endpoint for `route`, allocated in `arena`.
    pub fn endpoint(self: Gateway, arena: std.mem.Allocator, route: Route) RouteError!provider.Endpoint {
        const tag = std.meta.stringToEnum(provider.Tag, route.protocol) orelse return error.UnsupportedProtocol;
        switch (tag) {
            .gemini, .anthropic, .openai, .openai_compatible => {},
            else => return error.UnsupportedProtocol,
        }
        return .{
            .backend = .of(tag),
            .key = self.key,
            .base_url = try self.routeUrl(arena, route),
            .default_model = route.model,
            .extra_headers = self.extra_headers,
            .capture_headers = self.capture_headers,
        };
    }

    /// The decision-pool credentials for `route`, allocated in `arena`.
    pub fn decisionCredentials(self: Gateway, arena: std.mem.Allocator, route: Route) RouteError!Pool.Credentials {
        return .{
            .provider = std.meta.stringToEnum(Pool.Provider, route.protocol) orelse return error.UnsupportedProtocol,
            .api_key = self.key,
            .base_url = try self.routeUrl(arena, route),
            .model = route.model,
            .extra_headers = self.extra_headers,
            .capture_headers = self.capture_headers,
        };
    }

    fn routeUrl(self: Gateway, arena: std.mem.Allocator, route: Route) std.mem.Allocator.Error![:0]u8 {
        return std.mem.concatWithSentinel(arena, u8, &.{ self.url, route.path }, 0);
    }

    fn fetch(self: Gateway, comptime T: type, io: std.Io, arena: std.mem.Allocator, url: []const u8, options: ConfigOptions) !T {
        const uri = try std.Uri.parse(url);
        var host_buf: [std.Io.net.HostName.max_len]u8 = undefined;
        const host = try std.Io.net.HostName.fromUri(uri, &host_buf);
        const port = uri.port orelse if (std.ascii.eqlIgnoreCase(uri.scheme, "https")) @as(u16, 443) else 80;
        try http.probeConnect(io, host, port, options.connect_timeout_ms);

        var transport: http.Transport = .init(io, arena, .{
            .request_timeout_ms = options.request_timeout_ms,
            .retry_policy = options.retry_policy,
            .extra_headers = self.extra_headers,
            .log_tag = "gateway",
            .http_client = options.http_client,
        });
        defer transport.deinit();
        var bearer: http.BearerAuth = .{};
        const response = try transport.getJson(url, &.{try bearer.header(arena, self.key)}, T);
        // Not deinit'ed: its strings live in `arena`.
        return response.value;
    }
};

fn sameHeaders(a: []const std.http.Header, b: []const std.http.Header) bool {
    if (a.len != b.len) return false;
    for (a, b) |x, y| {
        if (!std.mem.eql(u8, x.name, y.name) or !std.mem.eql(u8, x.value, y.value)) return false;
    }
    return true;
}

const testing = std.testing;

const test_gateway: Gateway = .{ .url = "https://gw", .key = "tok", .capture_headers = &.{"x-gw-error"} };

test "Gateway.endpoint: the route's protocol at the gateway's URL, defaulting to the route's model" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const ep = try test_gateway.endpoint(a, .{ .protocol = "gemini", .path = "/gemini", .model = "default" });
    try testing.expectEqual(provider.Tag.gemini, ep.tag());
    try testing.expectEqualStrings("https://gw/gemini", ep.base_url.?);
    try testing.expectEqualStrings("tok", ep.key);
    try testing.expectEqualStrings("default", ep.defaultModel());
    // The gateway lists what else it serves.
    try testing.expectEqual(null, ep.models);
    try testing.expectEqualDeep(@as([]const []const u8, &.{"x-gw-error"}), ep.capture_headers);

    const any_model = try test_gateway.endpoint(a, .{ .protocol = "anthropic", .path = "/anthropic" });
    try testing.expectEqual(null, any_model.models);
    try testing.expectEqualStrings(provider.defaultModel(.anthropic), any_model.defaultModel());

    for ([_][]const u8{ "brand-new", "ollama", "codex" }) |protocol| {
        try testing.expectError(error.UnsupportedProtocol, test_gateway.endpoint(a, .{ .protocol = protocol, .path = "/x" }));
    }
}

test "Route.speaking: the route itself, an alternative with its model, or null" {
    const route: Route = .{
        .protocol = "typesafe",
        .path = "/decisions/typesafe",
        .model = "default",
        .alternatives = &.{.{ .protocol = "gemini", .path = "/decisions/gemini" }},
    };
    try testing.expectEqualStrings("/decisions/typesafe", route.speaking("typesafe").?.path);
    const gemini = route.speaking("gemini").?;
    try testing.expectEqualStrings("gemini", gemini.protocol);
    try testing.expectEqualStrings("/decisions/gemini", gemini.path);
    try testing.expectEqualStrings("default", gemini.model.?);
    try testing.expectEqual(null, route.speaking("anthropic"));
}

test "Gateway.decisionCredentials: decision providers only, keeping the gateway's error headers" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const c = try test_gateway.decisionCredentials(arena.allocator(), .{ .protocol = "typesafe", .path = "/typesafe" });
    try testing.expectEqual(Pool.Provider.typesafe, c.provider);
    try testing.expectEqualStrings("https://gw/typesafe", c.base_url.?);
    try testing.expectEqualStrings("tok", c.api_key);
    try testing.expectEqualDeep(@as([]const []const u8, &.{"x-gw-error"}), c.capture_headers);
    try testing.expectEqual(null, c.model);
    const named = try test_gateway.decisionCredentials(arena.allocator(), .{ .protocol = "gemini", .path = "/decisions", .model = "default" });
    try testing.expectEqualStrings("default", named.model.?);
    try testing.expectError(error.UnsupportedProtocol, test_gateway.decisionCredentials(arena.allocator(), .{ .protocol = "anthropic", .path = "/a" }));
}

test "Gateway.config: a fresh cached copy skips the fetch unless the request differs" {
    const Config = struct { agent: Route };
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(testing.io, ".", a);
    const path = try std.fs.path.join(a, &.{ dir, "gw.json" });

    const v1 = [_]std.http.Header{.{ .name = "X-Version", .value = "1" }};
    const gateway: Gateway = .{ .url = "http://127.0.0.1:1", .key = "tok", .extra_headers = &v1 };
    const now = std.Io.Clock.real.now(testing.io).toMilliseconds();
    try json.writeFileAtomic(testing.io, path, .{
        .fetched_ms = now,
        .url = "http://127.0.0.1:1/config",
        .headers = &v1,
        .config = Config{ .agent = .{ .protocol = "gemini", .path = "/g" } },
    }, .default_file);
    const config = try gateway.config(Config, testing.io, a, .{ .path = "/config", .cache_path = path });
    try testing.expectEqualStrings("/g", config.agent.path);

    // Another client version asks again, and the closed port fails it.
    const v2 = [_]std.http.Header{.{ .name = "X-Version", .value = "2" }};
    const upgraded: Gateway = .{ .url = gateway.url, .key = "tok", .extra_headers = &v2 };
    try testing.expectError(error.GatewayUnavailable, upgraded.config(Config, testing.io, a, .{ .path = "/config", .cache_path = path }));
}
