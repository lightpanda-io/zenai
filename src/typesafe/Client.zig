//! TypeSafe System One API client. https://docs.typesafe.ai
//!
//! The state is ingested once per request, so batch questions into one `ask`.

const std = @import("std");
const types = @import("types.zig");
const http = @import("../http.zig");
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

/// Endpoint that keeps processing in the US.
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

    const url = try self.transport.allocator.print("{s}/v1/systemone", .{self.base_url});
    defer self.transport.allocator.free(url);

    const assets: ?Assets = if (options.assets) |a| if (a.count() > 0) a else null else null;
    const request: AskRequest = .{
        .state = state,
        .model = options.model orelse self.default_model,
        .questions = questions,
        .assets = assets,
    };

    var header_buf: [3]std.http.Header = undefined;
    var headers: std.ArrayList(std.http.Header) = .initBuffer(&header_buf);
    headers.appendAssumeCapacity((try self.authHeader())[0]);
    if (needsImagesHeader(assets, questions))
        headers.appendAssumeCapacity(.{ .name = danger_zone_images_header, .value = "true" });
    if (options.long_context)
        headers.appendAssumeCapacity(.{ .name = danger_zone_long_context_header, .value = "true" });

    const compression: http.Compression = switch (options.compression orelse self.compression) {
        .none => .none,
        .gzip => if (assets != null) .gzip_huffman else .gzip,
    };
    return self.transport.postJsonCompressed(url, headers.items, request, compression, AskResponse);
}

/// Empty `assets` must already be null.
fn needsImagesHeader(assets: ?Assets, questions: Questions) bool {
    if (assets != null) return true;
    for (questions.entries) |entry| {
        if (entry.value == .box) return true;
    }
    return false;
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
    const assets: Assets = .init(&.{.{ .key = "img", .value = .{ .format = .png, .data = "\x00" } }});

    try std.testing.expect(!needsImagesHeader(null, plain));
    try std.testing.expect(needsImagesHeader(assets, plain));
    try std.testing.expect(needsImagesHeader(null, with_box));
}

test "envDefaultModel falls back to types.default_model when unset" {
    try std.testing.expectEqualStrings(types.default_model, envDefaultModel(.empty));
}
