//! TypeSafe System One API client. https://docs.typesafe.ai
//!
//! The state is ingested once per request, so batch questions into one `ask`.

const std = @import("std");
const types = @import("types.zig");
const http = @import("../http.zig");
const jsonutil = @import("../json.zig");
const retry = @import("../retry.zig");
const env = @import("../env.zig");

pub const RetryPolicy = retry.RetryPolicy;

const AskOptions = types.AskOptions;
const AskRequest = types.AskRequest;
const AskResponse = types.AskResponse;
const Assets = types.Assets;
const Compression = types.Compression;
const Content = types.Content;
const ListModelsResponse = types.ListModelsResponse;
const Questions = types.Questions;

const Client = @This();

transport: http.Transport,
api_key: []const u8,
base_url: []const u8,
default_model: []const u8,
compression: Compression,
bearer: http.BearerAuth = .{},

/// Vercel AI Gateway serves the same protocol at
/// `https://ai-gateway.vercel.sh/typesafe`, with model `typesafe-ai/jev`.
pub const default_base_url = "https://api.typesafe.ai";

/// Region-locked endpoint that guarantees US-only processing (1.1x token rate).
pub const us_base_url = "https://api.us.typesafe.ai";

/// The environment variable `envApiKey` reads.
pub const env_var_name = "TYPESAFE_API_KEY";

pub fn envApiKey(environ: std.process.Environ) ?[:0]const u8 {
    return env.get(environ, env_var_name);
}

/// The environment variable `envBaseUrl` reads.
pub const base_url_env_var_name = "TYPESAFE_BASE_URL";

pub fn envBaseUrl(environ: std.process.Environ) []const u8 {
    return env.get(environ, base_url_env_var_name) orelse default_base_url;
}

/// The environment variable `envDefaultModel` reads.
pub const default_model_env_var_name = "TYPESAFE_DEFAULT_MODEL";

pub fn envDefaultModel(environ: std.process.Environ) []const u8 {
    return env.get(environ, default_model_env_var_name) orelse types.default_model;
}

/// Opt-in header sent automatically when a request carries image `assets` or a
/// `box` question.
pub const danger_zone_images_header = "TypeSafe-Danger-Zone-Images";

/// Opt-in header sent automatically when `AskOptions.long_context` is true.
pub const danger_zone_long_context_header = "TypeSafe-Danger-Zone-Long-Context";

pub const InitOptions = struct {
    base_url: []const u8 = default_base_url,
    /// Model used when `AskOptions.model` is null.
    default_model: []const u8 = types.default_model,
    /// Request body compression for `ask`. `.gzip` compresses payloads of at
    /// least `types.compression_min_bytes` (1 KiB) with `Content-Encoding: gzip`.
    compression: Compression = .none,
    retry_policy: RetryPolicy = .{},
    /// Per-attempt wall-clock bound on non-streaming requests, from an
    /// established connection to the end of the body (connect excluded);
    /// exceeding it fails with `error.Timeout`. `null` waits indefinitely.
    request_timeout_ms: ?u32 = null,
    /// Borrowed `std.http.Client` to share a connection pool with other
    /// clients; see `http.Transport.Options.http_client`. Null owns one.
    http_client: ?*std.http.Client = null,
    /// Sent on every request after the auth header; borrowed, see
    /// `http.Transport.Options.extra_headers`.
    extra_headers: []const std.http.Header = &.{},
    /// Response headers to keep in `transport.last_headers`; borrowed, see
    /// `http.Transport.Options.capture_headers`.
    capture_headers: []const []const u8 = &.{},
};

/// `api_key`, `options.base_url`, and `options.default_model` are borrowed, not
/// copied: they must outlive the client.
pub fn init(io: std.Io, allocator: std.mem.Allocator, api_key: []const u8, options: InitOptions) Client {
    return .{
        .transport = .init(io, allocator, .{
            .retry_policy = options.retry_policy,
            .request_timeout_ms = options.request_timeout_ms,
            .http_client = options.http_client,
            .extra_headers = options.extra_headers,
            .capture_headers = options.capture_headers,
            .log_tag = "TypeSafe",
        }),
        .api_key = api_key,
        .base_url = options.base_url,
        .default_model = options.default_model,
        .compression = options.compression,
    };
}

pub fn deinit(self: *Client) void {
    self.bearer.deinit(self.transport.allocator);
    self.transport.deinit();
}

pub const Response = http.Response;

pub const ApiError = error{MissingApiKey} || http.FetchError;

fn authHeader(self: *Client) std.mem.Allocator.Error![1]std.http.Header {
    return .{try self.bearer.header(self.transport.allocator, self.api_key)};
}

/// Ask typed questions about `state`; each answer comes back under its
/// question's id. Read a `choice` through `AskResponse.choice`, which validates it.
///
/// 400 (e.g. context limit exceeded), 401 and 422 (malformed question) surface
/// as `error.ApiError` with the detail in `transport.last_error`.
///
/// Caller owns the returned `Response` and must call `deinit()`; every string
/// in the answers borrows it.
pub fn ask(
    self: *Client,
    state: Content,
    questions: Questions,
    options: AskOptions,
) ApiError!Response(AskResponse) {
    if (self.api_key.len == 0) return error.MissingApiKey;

    const allocator = self.transport.allocator;
    const url = try allocator.print("{s}/v1/systemone", .{self.base_url});
    defer allocator.free(url);

    const assets: ?Assets = if (options.assets) |a| if (a.count() > 0) a else null else null;
    const request: AskRequest = .{
        .state = state,
        .model = options.model orelse self.default_model,
        .questions = questions,
        .assets = assets,
    };

    const json_body = try jsonutil.stringifyAlloc(allocator, request, .{ .emit_null_optional_fields = false });
    defer allocator.free(json_body);

    const compression = options.compression orelse self.compression;
    const compressed: ?[]u8 = if (compression == .gzip and json_body.len >= types.compression_min_bytes)
        try gzipAlloc(allocator, json_body)
    else
        null;
    defer if (compressed) |buf| allocator.free(buf);

    var header_buf: [4]std.http.Header = undefined;
    var header_len: usize = 0;
    header_buf[header_len] = try self.bearer.header(allocator, self.api_key);
    header_len += 1;
    if (needsImagesHeader(assets, questions)) {
        header_buf[header_len] = .{ .name = danger_zone_images_header, .value = "true" };
        header_len += 1;
    }
    if (options.long_context) {
        header_buf[header_len] = .{ .name = danger_zone_long_context_header, .value = "true" };
        header_len += 1;
    }
    if (compressed != null) {
        header_buf[header_len] = .{ .name = "Content-Encoding", .value = "gzip" };
        header_len += 1;
    }

    return self.transport.fetchJson(.{
        .location = .{ .url = url },
        .method = .POST,
        .payload = compressed orelse json_body,
        .extra_headers = header_buf[0..header_len],
        .headers = .{ .content_type = .{ .override = "application/json" } },
    }, AskResponse);
}

fn needsImagesHeader(assets: ?Assets, questions: Questions) bool {
    if (assets) |a| {
        if (a.count() > 0) return true;
    }
    for (questions.entries) |entry| {
        if (entry.value == .box) return true;
    }
    return false;
}

/// Compress `data` into a newly-allocated gzip stream.
pub fn gzipAlloc(allocator: std.mem.Allocator, data: []const u8) std.mem.Allocator.Error![]u8 {
    var out: std.Io.Writer.Allocating = try .initCapacity(allocator, @max(64, data.len / 2));
    errdefer out.deinit();

    const window = try allocator.alloc(u8, std.compress.flate.max_window_len);
    defer allocator.free(window);
    const comp = try allocator.create(std.compress.flate.Compress);
    defer allocator.destroy(comp);

    comp.* = std.compress.flate.Compress.init(&out.writer, window, .gzip, .default) catch return error.OutOfMemory;
    comp.writer.writeAll(data) catch return error.OutOfMemory;
    comp.finish() catch return error.OutOfMemory;
    return out.toOwnedSlice();
}

/// List the model names and aliases this key may send in `AskOptions.model`.
/// Caller owns the returned `Response` and must call `deinit()`.
pub fn listModels(self: *Client) ApiError!Response(ListModelsResponse) {
    if (self.api_key.len == 0) return error.MissingApiKey;

    const url = try self.transport.allocator.print("{s}/v1/models", .{self.base_url});
    defer self.transport.allocator.free(url);

    const auth = try self.authHeader();
    return self.transport.getJson(url, &auth, ListModelsResponse);
}

test "ask and listModels reject an empty api key" {
    var client = init(std.testing.io, std.testing.allocator, "", .{});
    defer client.deinit();
    try std.testing.expectError(error.MissingApiKey, client.ask(
        .{ .text = "anything" },
        .init(&.{.{ .key = "q", .value = .noulText("Is this a complaint?") }}),
        .{},
    ));
    try std.testing.expectError(error.MissingApiKey, client.listModels());
}

test "needsImagesHeader detects assets and box questions" {
    const plain: Questions = .init(&.{.{ .key = "q", .value = .noulText("yes?") }});
    const with_box: Questions = .init(&.{.{ .key = "b", .value = .boxText("the mug") }});
    const assets: Assets = .init(&.{.{ .key = "img", .value = .{ .format = .png, .data_base64 = "AA==" } }});

    try std.testing.expect(!needsImagesHeader(null, plain));
    try std.testing.expect(!needsImagesHeader(.{}, plain));
    try std.testing.expect(needsImagesHeader(assets, plain));
    try std.testing.expect(needsImagesHeader(null, with_box));
}

test "gzipAlloc produces a valid gzip stream that round-trips" {
    const allocator = std.testing.allocator;
    var input_buf: std.Io.Writer.Allocating = .init(allocator);
    defer input_buf.deinit();
    for (0..64) |_| try input_buf.writer.writeAll("The pizza arrived cold and an hour late. ");
    const input = input_buf.written();
    const compressed = try gzipAlloc(allocator, input);
    defer allocator.free(compressed);

    // Gzip magic bytes and meaningful size reduction.
    try std.testing.expect(compressed.len > 18);
    try std.testing.expect(compressed.len < input.len);
    try std.testing.expectEqual(@as(u8, 0x1f), compressed[0]);
    try std.testing.expectEqual(@as(u8, 0x8b), compressed[1]);

    var in: std.Io.Reader = .fixed(compressed);
    var window: [std.compress.flate.max_window_len]u8 = undefined;
    var decomp: std.compress.flate.Decompress = .init(&in, .gzip, &window);
    var out: std.Io.Writer.Allocating = .init(allocator);
    defer out.deinit();
    _ = try decomp.reader.streamRemaining(&out.writer);

    try std.testing.expectEqualStrings(input, out.written());
}

test "envDefaultModel falls back to types.default_model when unset" {
    try std.testing.expectEqualStrings(types.default_model, envDefaultModel(.empty));
}
