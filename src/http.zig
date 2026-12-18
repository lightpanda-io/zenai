const std = @import("std");
const builtin = @import("builtin");
const json = @import("json.zig");
const retry = @import("retry.zig");

const log = std.log.scoped(.zenai);

/// Error set returned by `Transport.fetchJson`. Each provider's `ApiError`
/// is a superset, adding its own preflight errors (`MissingApiKey` for the
/// keyed providers; keenable, which supports keyless calls, adds
/// `MissingAppTitle` instead).
pub const FetchError = error{
    ApiError,
    EmptyResponse,
} || std.http.Client.FetchError || std.json.ParseError(std.json.Scanner) || std.mem.Allocator.Error || std.Uri.ParseError;

/// Non-2xx detail captured by `Transport.setErrorDetail` for later
/// inspection. `message` is the one-line message of a provider JSON error
/// (see `extractErrorMessage`), otherwise the raw body; null when the body
/// was empty.
/// Owns `message`; `set` frees the previous message, `deinit` the last.
pub const ErrorDetail = struct {
    status: ?u10 = null,
    message: ?[]u8 = null,

    pub fn set(self: *ErrorDetail, allocator: std.mem.Allocator, status: u10, body: []const u8) void {
        self.setLogged(allocator, status, body, null);
    }

    pub fn setLogged(self: *ErrorDetail, allocator: std.mem.Allocator, status: u10, body: []const u8, log_tag: ?[]const u8) void {
        self.status = status;
        if (self.message) |old| allocator.free(old);
        self.message = null;
        if (body.len > 0) {
            if (log_tag) |tag| log.err("{s} API error (HTTP {d}): {s}", .{ tag, status, body });
            self.message = extractErrorMessage(allocator, body) orelse (allocator.dupe(u8, body) catch null);
        }
    }

    pub fn deinit(self: *ErrorDetail, allocator: std.mem.Allocator) void {
        if (self.message) |b| allocator.free(b);
        self.* = .{};
    }

    /// A copy owning its own `message`, to keep past the client's next call
    /// or `deinit`.
    pub fn dupe(self: ErrorDetail, allocator: std.mem.Allocator) std.mem.Allocator.Error!ErrorDetail {
        return .{
            .status = self.status,
            .message = if (self.message) |m| try allocator.dupe(u8, m) else null,
        };
    }
};

/// The response headers named by `Transport.Options.capture_headers`. A
/// header sent twice keeps its first value. Owns every name and value.
pub const CapturedHeaders = struct {
    items: []std.http.Header = &.{},

    /// The value of `name`, any case; null when absent.
    pub fn get(self: CapturedHeaders, name: []const u8) ?[]const u8 {
        for (self.items) |h| {
            if (std.ascii.eqlIgnoreCase(h.name, name)) return h.value;
        }
        return null;
    }

    pub fn deinit(self: *CapturedHeaders, allocator: std.mem.Allocator) void {
        freeStrings(allocator, self.items);
        allocator.free(self.items);
        self.* = .{};
    }

    pub fn dupe(self: CapturedHeaders, allocator: std.mem.Allocator) std.mem.Allocator.Error!CapturedHeaders {
        const items = try allocator.alloc(std.http.Header, self.items.len);
        var done: usize = 0;
        errdefer {
            freeStrings(allocator, items[0..done]);
            allocator.free(items);
        }
        for (self.items, items) |h, *out| {
            const name = try allocator.dupe(u8, h.name);
            errdefer allocator.free(name);
            out.* = .{ .name = name, .value = try allocator.dupe(u8, h.value) };
            done += 1;
        }
        return .{ .items = items };
    }

    /// The first value of each of `names` in `head`, copied: a head's bytes
    /// are only valid until its body is read.
    pub fn fromHead(allocator: std.mem.Allocator, names: []const []const u8, head: std.http.Client.Response.Head) std.mem.Allocator.Error!CapturedHeaders {
        var borrowed: std.ArrayList(std.http.Header) = .empty;
        defer borrowed.deinit(allocator);
        for (names) |name| {
            var it = head.iterateHeaders();
            while (it.next()) |h| if (std.ascii.eqlIgnoreCase(h.name, name)) {
                try borrowed.append(allocator, .{ .name = name, .value = h.value });
                break;
            };
        }
        return (CapturedHeaders{ .items = borrowed.items }).dupe(allocator);
    }

    fn freeStrings(allocator: std.mem.Allocator, items: []const std.http.Header) void {
        for (items) |h| {
            allocator.free(h.name);
            allocator.free(h.value);
        }
    }
};

/// An `Authorization: Bearer <token>` header whose value is built on first use
/// and cached.
pub const BearerAuth = struct {
    value: ?[]const u8 = null,

    pub fn header(self: *BearerAuth, allocator: std.mem.Allocator, token: []const u8) std.mem.Allocator.Error!std.http.Header {
        if (self.value == null) self.value = try allocator.print("Bearer {s}", .{token});
        return .{ .name = "Authorization", .value = self.value.? };
    }

    /// Frees the cached value; the next `header` call rebuilds it, so this
    /// also discards a stale token.
    pub fn deinit(self: *BearerAuth, allocator: std.mem.Allocator) void {
        if (self.value) |v| allocator.free(v);
        self.* = .{};
    }
};

pub const ProbeError = error{
    ConnectTimeout,
    /// Every address refused the connection or was unreachable.
    ConnectionRefused,
    SystemResources,
} || std.Io.net.HostName.LookupError;

/// Opens and closes a TCP connection to `host:port`, failing after
/// `timeout_ms`. std's connect has no deadline (`ConnectTcpOptions.timeout`
/// panics as unimplemented), so a host that drops SYNs holds a request for
/// the kernel's SYN retries, ~2 min on Linux. The DNS lookup is not bounded.
/// Always succeeds on Windows.
pub fn probeConnect(io: std.Io, host: std.Io.net.HostName, port: u16, timeout_ms: u32) ProbeError!void {
    if (comptime builtin.os.tag == .windows) return;
    var results: [32]std.Io.net.HostName.LookupResult = undefined;
    var queue: std.Io.Queue(std.Io.net.HostName.LookupResult) = .init(&results);
    try host.lookup(addrConfigIo(io), &queue, .{ .port = port });

    const deadline: std.Io.Clock.Timestamp = .fromNow(io, .{ .raw = .fromMilliseconds(timeout_ms), .clock = .awake });
    var timed_out = false;
    while (queue.getOne(io)) |result| switch (result) {
        .canonical_name => {},
        .address => |address| {
            const left = std.Io.Clock.Timestamp.now(io, .awake).durationTo(deadline).raw.toMilliseconds();
            if (left <= 0) return error.ConnectTimeout;
            connectWithin(address, @intCast(@min(left, std.math.maxInt(i32)))) catch |err| switch (err) {
                error.ConnectTimeout => {
                    timed_out = true;
                    continue;
                },
                error.ConnectionRefused => continue,
                error.SystemResources => |e| return e,
            };
            return;
        },
    } else |err| switch (err) {
        error.Canceled => |e| return e,
        error.Closed => {},
    }
    return if (timed_out) error.ConnectTimeout else error.ConnectionRefused;
}

fn connectWithin(address: std.Io.net.IpAddress, timeout_ms: i32) error{ ConnectTimeout, ConnectionRefused, SystemResources }!void {
    const posix = std.posix;
    const family: u32 = switch (address) {
        .ip4 => posix.AF.INET,
        .ip6 => posix.AF.INET6,
    };
    const nonblock_flags = if (@hasDecl(posix.SOCK, "NONBLOCK")) posix.SOCK.NONBLOCK | posix.SOCK.CLOEXEC else 0;
    const rc = posix.system.socket(family, posix.SOCK.STREAM | nonblock_flags, 0);
    if (posix.errno(rc) != .SUCCESS) return error.SystemResources;
    const fd: posix.fd_t = @intCast(rc);
    defer _ = posix.system.close(fd);
    if (nonblock_flags == 0) {
        if (posix.errno(posix.system.fcntl(fd, posix.F.SETFL, @as(u32, @bitCast(posix.O{ .NONBLOCK = true })))) != .SUCCESS) return error.SystemResources;
    }

    var in: posix.sockaddr.in = undefined;
    var in6: posix.sockaddr.in6 = undefined;
    const sa: *const posix.sockaddr, const len: posix.socklen_t = switch (address) {
        .ip4 => |a| blk: {
            in = .{ .port = std.mem.nativeToBig(u16, a.port), .addr = @bitCast(a.bytes) };
            break :blk .{ @ptrCast(&in), @sizeOf(posix.sockaddr.in) };
        },
        .ip6 => |a| blk: {
            in6 = .{ .port = std.mem.nativeToBig(u16, a.port), .flowinfo = a.flow, .addr = a.bytes, .scope_id = a.interface.index };
            break :blk .{ @ptrCast(&in6), @sizeOf(posix.sockaddr.in6) };
        },
    };
    switch (posix.errno(posix.system.connect(fd, sa, len))) {
        .SUCCESS => return,
        .INPROGRESS, .INTR => {},
        else => return error.ConnectionRefused,
    }
    var fds = [_]posix.pollfd{.{ .fd = fd, .events = posix.POLL.OUT, .revents = 0 }};
    const ready = posix.poll(&fds, timeout_ms) catch return error.SystemResources;
    if (ready == 0) return error.ConnectTimeout;
    var so_error: i32 = 0;
    var so_len: posix.socklen_t = @sizeOf(i32);
    if (posix.errno(posix.system.getsockopt(fd, posix.SOL.SOCKET, posix.SO.ERROR, @ptrCast(&so_error), &so_len)) != .SUCCESS or so_error != 0)
        return error.ConnectionRefused;
}

/// A `std.http.Client` set up the way a `Transport` makes its own: DNS
/// lookups go through `addrConfigIo`. Use it to build a client to share
/// through `Transport.Options.http_client`. The caller owns it and calls
/// `deinit` once no transport uses it.
pub fn newClient(io: std.Io, allocator: std.mem.Allocator) std.http.Client {
    return .{ .allocator = allocator, .io = addrConfigIo(io) };
}

/// `io` with DNS lookups that skip IPv6 when this host can't reach the IPv6
/// internet, as glibc's `AI_ADDRCONFIG` does. `newClient` applies it.
///
/// Zig 0.17's `HostName.connect` starts a connect per resolved address with
/// `io.async`. On `Io.Threaded.init_single_threaded` (what lightpanda uses)
/// that runs each one to completion in turn, so a blackholed IPv6 address
/// blocks until its SYN times out (~2 min on Linux) before the request goes
/// out. That is the case on a network that advertises an IPv6 default route
/// without giving the host a global address.
///
/// Only the first `Io` implementation seen is wrapped (the vtable lives in a
/// global, since clients are returned by value); any other passes through.
pub fn addrConfigIo(io: std.Io) std.Io {
    if (AddrConfig.state.cmpxchgStrong(.unset, .building, .acquire, .acquire) == null) {
        AddrConfig.inner = io.vtable;
        AddrConfig.vtable = io.vtable.*;
        AddrConfig.vtable.netLookup = addrConfigNetLookup;
        AddrConfig.state.store(.ready, .release);
    }
    while (AddrConfig.state.load(.acquire) != .ready) std.atomic.spinLoopHint();
    if (AddrConfig.inner != io.vtable) return io;
    return .{ .userdata = io.userdata, .vtable = &AddrConfig.vtable };
}

const AddrConfig = struct {
    var state: std.atomic.Value(enum(u8) { unset, building, ready }) = .init(.unset);
    var inner: *const std.Io.VTable = undefined;
    var vtable: std.Io.VTable = undefined;
};

fn addrConfigNetLookup(
    userdata: ?*anyopaque,
    host_name: std.Io.net.HostName,
    results: *std.Io.Queue(std.Io.net.HostName.LookupResult),
    options: std.Io.net.HostName.LookupOptions,
) std.Io.net.HostName.LookupError!void {
    var opts = options;
    if (opts.family == null and !hasUsableIp6(.{ .userdata = userdata, .vtable = AddrConfig.inner })) {
        opts.family = .ip4;
    }
    return AddrConfig.inner.netLookup(userdata, host_name, results, opts);
}

/// Probed per lookup, so a network change is picked up. A UDP connect sends
/// nothing, but makes the kernel pick a route and source address for a global
/// IPv6 destination (Google Public DNS).
fn hasUsableIp6(io: std.Io) bool {
    const probe = std.Io.net.IpAddress.parse("2001:4860:4860::8888", 53) catch unreachable;
    const stream = probe.connect(io, .{ .mode = .dgram }) catch |err| return switch (err) {
        error.NetworkUnreachable,
        error.HostUnreachable,
        error.AddressUnavailable,
        error.AddressFamilyUnsupported,
        => false,
        // Unsure: keep IPv6 rather than break an IPv6-only host.
        else => true,
    };
    defer stream.close(io);
    return isUsableIp6Source(stream.socket.address);
}

fn isUsableIp6Source(address: std.Io.net.IpAddress) bool {
    return switch (address) {
        .ip6 => |a| !a.isLinkLocal() and !a.isLoopBack(),
        .ip4 => false,
    };
}

/// Cross-thread trigger for aborting an in-flight HTTP request. A request path
/// arms it with the active connection's stream around the blocking read (see
/// `armInterrupt`); another thread (the SIGINT handler) calls `fire` to
/// `shutdown` that socket, which unblocks the read so the request returns an
/// error instead of waiting for the server. The errored connection is dropped
/// from the pool by `Request.deinit`.
///
/// `fire` is sticky: one landing before the socket is armed (during connect/TLS)
/// is honored by `arm` rather than lost. `reset` clears it per turn.
pub const Interrupt = struct {
    /// The armed connection's stream reader, which carries both the stream
    /// and the `Io` needed to shut it down.
    reader: std.atomic.Value(?*const std.Io.net.Stream.Reader) = .init(null),
    fired: std.atomic.Value(bool) = .init(false),

    fn arm(self: *Interrupt, reader: *const std.Io.net.Stream.Reader) void {
        self.reader.store(reader, .release);
        if (self.fired.load(.acquire)) reader.stream.shutdown(reader.io, .both) catch {};
    }

    fn disarm(self: *Interrupt) void {
        self.reader.store(null, .release);
    }

    pub fn fire(self: *Interrupt) void {
        self.fired.store(true, .release);
        if (self.reader.load(.acquire)) |r| r.stream.shutdown(r.io, .both) catch {};
    }

    pub fn isFired(self: *const Interrupt) bool {
        return self.fired.load(.acquire);
    }

    /// Clear armed + fired state so the interrupt is reusable next turn.
    pub fn reset(self: *Interrupt) void {
        self.fired.store(false, .release);
        self.reader.store(null, .release);
    }
};

/// Arms an optional `Interrupt` with `req`'s connection stream so a cross-thread
/// `Interrupt.fire` can abort a blocking read on that connection. The guard
/// must outlive the read but be torn down before `req.deinit` (LIFO) so a late
/// `fire` can't `shutdown` a socket the pool has already recycled:
///
///     var guard = http.armInterrupt(interrupt, &req);
///     defer guard.deinit();
///     errdefer guard.poison();   // also poison on non-error abort paths
pub const InterruptGuard = struct {
    interrupt: ?*Interrupt,
    req: *std.http.Client.Request,

    /// Mark the connection unusable so `req.deinit` destroys it rather than
    /// returning a socket with unknown framing (after an abort or read error)
    /// to the pool. `receiveHead` only auto-marks `closing` once it succeeds,
    /// so an abort during the header or body read must poison explicitly.
    pub fn poison(self: InterruptGuard) void {
        if (self.req.connection) |conn| conn.closing = true;
    }

    pub fn deinit(self: InterruptGuard) void {
        if (self.interrupt) |it| it.disarm();
    }
};

pub fn armInterrupt(interrupt: ?*Interrupt, req: *std.http.Client.Request) InterruptGuard {
    if (interrupt) |it| {
        if (req.connection) |conn| it.arm(&conn.stream_reader);
    }
    return .{ .interrupt = interrupt, .req = req };
}

/// Bounds a request's wall-clock time from an established connection to the
/// end of the response body. A `Transport` makes one on its first timed
/// request and keeps it until `deinit`: a thread that sleeps until the armed
/// deadline, then shuts the connection's socket down through a private
/// `Interrupt`, exactly as a Ctrl-C would, so the blocking read fails instead
/// of waiting on the server. The connect phase is out of reach: std's
/// `ConnectTcpOptions.timeout` is declared but unimplemented.
///
/// A thread because std 0.17 has no portable deadline on a stream read:
/// `Stream.Reader` reads through `io.operate` with no timeout; `SO_RCVTIMEO`
/// makes the read fail with `EAGAIN`, which `Io.Threaded` treats as a bug
/// (a panic in debug builds); `operateTimeout` on Windows returns without
/// cancelling the pending receive; and consumers run a single-threaded
/// `Io.Threaded`, where `io.concurrent` is unavailable and cancellation is a
/// no-op. One slot, since a transport runs one request at a time, and one
/// fixed deadline per attempt, so not suitable for long-lived streams.
const Watchdog = struct {
    io: std.Io,
    thread: std.Thread,
    /// Guards `deadline` and `stopping`, and firing `interrupt`: once
    /// `disarm` holds it, the thread can no longer touch the socket.
    mutex: std.Io.Mutex = .init,
    /// Bumped under `mutex` on every change; the thread futex-waits on it.
    epoch: std.atomic.Value(u32) = .init(0),
    deadline: ?std.Io.Clock.Timestamp = null,
    stopping: bool = false,
    interrupt: Interrupt = .{},

    fn create(io: std.Io, allocator: std.mem.Allocator) error{ OutOfMemory, SystemResources }!*Watchdog {
        const self = try allocator.create(Watchdog);
        errdefer allocator.destroy(self);
        self.* = .{ .io = io, .thread = undefined };
        // Default stack: under libc it also holds the host's static TLS, which
        // can outgrow a small fixed size and fail the spawn.
        self.thread = std.Thread.spawn(.{}, run, .{self}) catch return error.SystemResources;
        return self;
    }

    fn destroy(self: *Watchdog, allocator: std.mem.Allocator) void {
        self.mutex.lockUncancelable(self.io);
        self.stopping = true;
        self.unlockChanged();
        self.thread.join();
        allocator.destroy(self);
    }

    fn run(self: *Watchdog) void {
        const io = self.io;
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        while (!self.stopping) {
            const epoch = self.epoch.load(.monotonic);
            var timeout: std.Io.Timeout = .none;
            if (self.deadline) |d| {
                if (d.compare(.lte, .now(io, .awake))) {
                    self.interrupt.fire();
                    self.deadline = null;
                    continue;
                }
                timeout = .{ .deadline = d };
            }
            self.mutex.unlock(io);
            // Wakes on a change, the deadline, or spuriously; the loop rechecks.
            io.futexWaitTimeout(u32, &self.epoch.raw, epoch, timeout) catch {};
            self.mutex.lockUncancelable(io);
        }
    }

    /// Shut `req`'s connection down `timeout_ms` from now unless `disarm`
    /// comes first.
    fn arm(self: *Watchdog, req: *std.http.Client.Request, timeout_ms: u32) void {
        self.mutex.lockUncancelable(self.io);
        self.interrupt.reset();
        if (req.connection) |conn| self.interrupt.arm(&conn.stream_reader);
        self.deadline = .fromNow(self.io, .{ .raw = .fromMilliseconds(timeout_ms), .clock = .awake });
        self.unlockChanged();
    }

    /// Must run before `req.deinit`, so the thread can't shut down a socket
    /// the pool has recycled. Returns whether the deadline fired, possibly
    /// just after the body had already completed: the caller poisons the
    /// connection either way.
    fn disarm(self: *Watchdog) bool {
        self.mutex.lockUncancelable(self.io);
        self.deadline = null;
        self.interrupt.disarm();
        const fired = self.interrupt.isFired();
        self.unlockChanged();
        return fired;
    }

    fn isFired(self: *const Watchdog) bool {
        return self.interrupt.isFired();
    }

    fn unlockChanged(self: *Watchdog) void {
        _ = self.epoch.fetchAdd(1, .monotonic);
        self.mutex.unlock(self.io);
        self.io.futexWake(u32, &self.epoch.raw, 1);
    }
};

/// A per-attempt time bound: the transport's watchdog and the limit.
const Deadline = struct {
    watchdog: *Watchdog,
    timeout_ms: u32,
};

/// The HTTP plumbing every API client shares: the `std.http.Client` and its
/// connection pool (its own, or one borrowed from the caller), the retry and
/// timeout policy, the detail of the last failed request, and an optional
/// interrupt. Each client embeds one as its `transport` field and keeps only
/// what is its own: auth headers, URLs and request shapes.
pub const Transport = struct {
    allocator: std.mem.Allocator,
    /// Reach it through `httpClient()`.
    http_client: union(enum) {
        owned: std.http.Client,
        borrowed: *std.http.Client,
    },
    /// Retry policy applied to every non-streaming request.
    retry_policy: retry.RetryPolicy,
    /// Per-attempt wall-clock bound on non-streaming requests, from an
    /// established connection to the end of the body (connect excluded);
    /// exceeding it fails with `error.Timeout`. `null` waits indefinitely.
    /// The first timed request starts one thread that serves every later one
    /// (see `Watchdog`); `deinit` stops it.
    request_timeout_ms: ?u32,
    /// Names the provider when a failed request is logged; null logs nothing.
    log_tag: ?[]const u8,
    /// Sent on every request after the client's own headers. Borrowed.
    extra_headers: []const std.http.Header,
    /// Response headers to keep in `last_headers`. Borrowed.
    capture_headers: []const []const u8,
    /// Status and message of the most recent failed request.
    last_error: ErrorDetail = .{},
    /// The `capture_headers` of the most recent response, successful or not.
    /// Cleared when a request starts.
    last_headers: CapturedHeaders = .{},
    /// Set by the host so a SIGINT can abort an in-flight request mid-read.
    interrupt: ?*Interrupt = null,
    /// Enforces `request_timeout_ms`; started on the first timed request.
    /// Heap-allocated so the transport can still be moved.
    watchdog: ?*Watchdog = null,

    pub const Options = struct {
        retry_policy: retry.RetryPolicy = .{},
        request_timeout_ms: ?u32 = null,
        log_tag: ?[]const u8 = null,
        /// Headers sent on every request after the client's own (auth)
        /// headers, for what a backend or gateway reads beyond the API, e.g.
        /// Hugging Face's `X-HF-Bill-To`. Borrowed: the slice and its strings
        /// must outlive the transport.
        extra_headers: []const std.http.Header = &.{},
        /// Response headers to keep in `last_headers`, e.g. a gateway's error
        /// code or `Deprecation`/`Sunset`. Borrowed, like `extra_headers`.
        capture_headers: []const []const u8 = &.{},
        /// A `std.http.Client` to send requests through, borrowed: `deinit`
        /// leaves it open, and it must outlive the transport. Transports given
        /// the same one share its connection pool and CA bundle, so a request
        /// to a host another one already reached skips the TCP and TLS
        /// handshakes, and the system CA bundle is scanned once. Null (the
        /// default) makes one the transport owns.
        ///
        /// Build it with `newClient`, which resolves hosts the way an owned
        /// one does (`addrConfigIo`). Connections are made with the shared
        /// client's `io` and `allocator`; response bodies still come from the
        /// transport's allocator.
        ///
        /// Sharing it across threads is safe when its allocator is:
        /// `std.http.Client.request` takes the connection pool's mutex and the
        /// CA bundle's lock, and a request holds its connection alone until
        /// it is done. Don't reset its `now` to null or change its proxies
        /// while requests are in flight. A zenai client itself is still for
        /// one thread at a time.
        http_client: ?*std.http.Client = null,
    };

    pub fn init(io: std.Io, allocator: std.mem.Allocator, options: Options) Transport {
        return .{
            .allocator = allocator,
            .http_client = if (options.http_client) |c| .{ .borrowed = c } else .{ .owned = newClient(io, allocator) },
            .retry_policy = options.retry_policy,
            .request_timeout_ms = options.request_timeout_ms,
            .log_tag = options.log_tag,
            .extra_headers = options.extra_headers,
            .capture_headers = options.capture_headers,
        };
    }

    /// Frees `last_error` and `last_headers`, stops the timeout thread, and
    /// closes the connections of a client it owns.
    pub fn deinit(self: *Transport) void {
        self.last_error.deinit(self.allocator);
        self.last_headers.deinit(self.allocator);
        if (self.watchdog) |w| w.destroy(self.allocator);
        switch (self.http_client) {
            .owned => |*c| c.deinit(),
            .borrowed => {},
        }
    }

    /// The client requests go through.
    pub fn httpClient(self: *Transport) *std.http.Client {
        return switch (self.http_client) {
            .owned => |*c| c,
            .borrowed => |c| c,
        };
    }

    /// Record a non-2xx response (or an unparseable 2xx body) in `last_error`.
    pub fn setErrorDetail(self: *Transport, status: u10, body: []const u8) void {
        self.last_error.setLogged(self.allocator, status, body, self.log_tag);
    }

    /// Replace `last_headers` with `head`'s values of `capture_headers`.
    fn captureHead(self: *Transport, head: std.http.Client.Response.Head) std.mem.Allocator.Error!void {
        if (self.capture_headers.len == 0) return;
        self.setLastHeaders(try .fromHead(self.allocator, self.capture_headers, head));
    }

    fn setLastHeaders(self: *Transport, captured: CapturedHeaders) void {
        self.last_headers.deinit(self.allocator);
        self.last_headers = captured;
    }

    /// Fetch + retry + JSON parse. On a non-retryable HTTP error response,
    /// records it in `last_error` and returns `error.ApiError`. Each attempt is
    /// bounded by `request_timeout_ms` (see `Watchdog`).
    pub fn fetchJson(self: *Transport, request: std.http.Client.FetchOptions, comptime T: type) FetchError!Response(T) {
        var options = request;
        options.extra_headers = try self.withExtraHeaders(request.extra_headers);
        defer self.freeHeaders(request.extra_headers, options.extra_headers);
        self.last_headers.deinit(self.allocator);
        const client = self.httpClient();
        const policy = self.retry_policy;
        const deadline: ?Deadline = if (self.request_timeout_ms) |ms| .{
            .watchdog = self.watchdog orelse w: {
                self.watchdog = try Watchdog.create(client.io, self.allocator);
                break :w self.watchdog.?;
            },
            .timeout_ms = ms,
        } else null;
        var attempt: u8 = 0;
        while (true) : (attempt += 1) {
            var response_buf: std.Io.Writer.Allocating = .init(self.allocator);
            var keep_buf = false;
            defer if (!keep_buf) response_buf.deinit();

            var hints: HeadHints = .{ .names = self.capture_headers };
            const status = fetchCapturingHead(self.allocator, client, options, &response_buf.writer, self.interrupt, deadline, &hints) catch |err| {
                hints.captured.deinit(self.allocator);
                // Don't retry a request the user cancelled.
                if (self.interrupted()) return err;
                if (retry.isRetryableFetchError(err) and attempt + 1 < policy.max_attempts) {
                    retry.sleepBackoff(client.io, attempt, policy);
                    continue;
                }
                return err;
            };

            self.setLastHeaders(hints.captured);
            const body = response_buf.written();
            const status_code: u10 = @backingInt(status);
            if (status_code >= 200 and status_code < 300) {
                if (body.len == 0) return error.EmptyResponse;
                const parsed = std.json.parseFromSlice(T, self.allocator, body, .{ .ignore_unknown_fields = true }) catch |err| {
                    self.setUnparsedDetail(status_code, err, body);
                    return err;
                };
                keep_buf = true;
                return .{ .value = parsed.value, .json_buf = response_buf, .parsed = parsed };
            }

            const retryable = hints.should_retry orelse retry.isRetryableStatus(status_code);
            if (retryable and attempt + 1 < policy.max_attempts) {
                retry.sleepBackoffHinted(client.io, attempt, policy, hints.retry_after_ms);
                continue;
            }
            self.setErrorDetail(status_code, body);
            return error.ApiError;
        }
    }

    /// `fetchJson` for a GET.
    pub fn getJson(self: *Transport, url: []const u8, headers: []const std.http.Header, comptime T: type) FetchError!Response(T) {
        return self.fetchJson(.{
            .location = .{ .url = url },
            .method = .GET,
            .extra_headers = headers,
        }, T);
    }

    /// `fetchJson` for a JSON POST: encodes `body` with `encodeBody` and sets
    /// the content type.
    pub fn postJson(self: *Transport, url: []const u8, headers: []const std.http.Header, body: anytype, comptime T: type) FetchError!Response(T) {
        return self.postJsonCompressed(url, headers, body, .none, T);
    }

    /// `postJson` that compresses a body of at least `compression_min_bytes`
    /// and adds `Content-Encoding: gzip`, unless `compression` is `.none`.
    pub fn postJsonCompressed(
        self: *Transport,
        url: []const u8,
        headers: []const std.http.Header,
        body: anytype,
        compression: Compression,
        comptime T: type,
    ) FetchError!Response(T) {
        const payload = try encodeBody(self.allocator, body);
        defer self.allocator.free(payload);
        if (compression == .none or payload.len < compression_min_bytes) return self.postPayload(url, headers, payload, T);

        const gzipped = try gzipAlloc(self.allocator, payload, compression == .gzip_huffman);
        defer self.allocator.free(gzipped);
        const all_headers = try self.allocator.alloc(std.http.Header, headers.len + 1);
        defer self.allocator.free(all_headers);
        @memcpy(all_headers[0..headers.len], headers);
        all_headers[headers.len] = .{ .name = "Content-Encoding", .value = "gzip" };
        return self.postPayload(url, all_headers, gzipped, T);
    }

    fn postPayload(self: *Transport, url: []const u8, headers: []const std.http.Header, payload: []const u8, comptime T: type) FetchError!Response(T) {
        return self.fetchJson(.{
            .location = .{ .url = url },
            .method = .POST,
            .payload = payload,
            .extra_headers = headers,
            .headers = .{ .content_type = .{ .override = "application/json" } },
        }, T);
    }

    /// POST `body` and stream the Server-Sent Events response, invoking
    /// `callback` with each parsed `data:` event of type `EventT` until the
    /// stream ends (EOF or OpenAI's `[DONE]` sentinel). Never retried.
    pub fn streamSse(
        self: *Transport,
        url: []const u8,
        headers: []const std.http.Header,
        body: anytype,
        comptime EventT: type,
        context: anytype,
        callback: *const fn (@TypeOf(context), EventT) void,
    ) SseError!void {
        const payload = try encodeBody(self.allocator, body);
        defer self.allocator.free(payload);
        return self.streamLines(url, headers, payload, EventT, context, callback, frameSse);
    }

    /// POST `body` and stream a newline-delimited JSON (NDJSON) response — one
    /// JSON object per line, no `data:` framing or `[DONE]` sentinel, as
    /// Ollama's native `/api/chat` emits — invoking `callback` with each
    /// parsed line. Never retried.
    pub fn streamNdjson(
        self: *Transport,
        url: []const u8,
        headers: []const std.http.Header,
        body: anytype,
        comptime EventT: type,
        context: anytype,
        callback: *const fn (@TypeOf(context), EventT) void,
    ) SseError!void {
        const payload = try encodeBody(self.allocator, body);
        defer self.allocator.free(payload);
        return self.streamLines(url, headers, payload, EventT, context, callback, frameNdjson);
    }

    /// Whether the host fired the interrupt, i.e. the user cancelled.
    pub fn interrupted(self: *const Transport) bool {
        const it = self.interrupt orelse return false;
        return it.isFired();
    }

    /// Record the head of a 2xx body that failed to parse.
    fn setUnparsedDetail(self: *Transport, status: u10, err: anyerror, body: []const u8) void {
        var buf: [320]u8 = undefined;
        const head = body[0..@min(body.len, 256)];
        const message = std.mem.print(&buf, "unexpected response ({s}): {s}", .{ @errorName(err), head }) catch head;
        self.setErrorDetail(status, message);
    }

    /// Shared body of `streamSse`/`streamNdjson`, which differ only in
    /// `frame`. A stale socket fails before the head, so no event has reached
    /// `callback` yet and the stream can start over.
    fn streamLines(
        self: *Transport,
        url: []const u8,
        headers: []const std.http.Header,
        payload: []const u8,
        comptime EventT: type,
        context: anytype,
        callback: *const fn (@TypeOf(context), EventT) void,
        comptime frame: fn ([]const u8) LineFrame,
    ) SseError!void {
        const all = try self.withExtraHeaders(headers);
        defer self.freeHeaders(headers, all);
        self.last_headers.deinit(self.allocator);
        return reconnectOnStale(SseError!void, self.interrupt, streamLinesOnce, .{
            self, url, all, payload, EventT, context, callback, frame,
        });
    }

    /// `base` followed by `extra_headers`: `base` itself when there are none,
    /// else a copy to release with `freeHeaders`.
    fn withExtraHeaders(self: *Transport, base: []const std.http.Header) std.mem.Allocator.Error![]const std.http.Header {
        if (self.extra_headers.len == 0) return base;
        return std.mem.concat(self.allocator, std.http.Header, &.{ base, self.extra_headers });
    }

    /// Release what `withExtraHeaders(base)` returned.
    fn freeHeaders(self: *Transport, base: []const std.http.Header, headers: []const std.http.Header) void {
        if (headers.ptr != base.ptr) self.allocator.free(headers);
    }
};

/// A single HTTP round-trip into `response_writer`, mirroring
/// `std.http.Client.fetch` (redirects, content-encoding) but arming
/// `interrupt` with the connection's stream around the blocking read so a
/// SIGINT on another thread can abort it. Returns the response status.
pub fn fetchInterruptible(
    allocator: std.mem.Allocator,
    client: *std.http.Client,
    options: std.http.Client.FetchOptions,
    response_writer: *std.Io.Writer,
    interrupt: ?*Interrupt,
) std.http.Client.FetchError!std.http.Status {
    var hints: HeadHints = .{};
    return fetchCapturingHead(allocator, client, options, response_writer, interrupt, null, &hints);
}

/// Request body compression for `Transport.postJsonCompressed`.
pub const Compression = enum {
    none,
    /// LZ77 at level 3: for text bodies.
    gzip,
    /// Huffman coding only: for bodies dominated by base64 or other
    /// high-entropy data, where string matching costs time and finds nothing.
    gzip_huffman,
};

/// Smallest JSON body that `.gzip` compresses.
pub const compression_min_bytes: usize = 1024;

/// Compress `data` into a newly-allocated gzip stream.
fn gzipAlloc(allocator: std.mem.Allocator, data: []const u8, huffman_only: bool) std.mem.Allocator.Error![]u8 {
    const flate = std.compress.flate;
    var out: std.Io.Writer.Allocating = try .initCapacity(allocator, @max(64, data.len));
    errdefer out.deinit();

    const window = try allocator.alloc(u8, flate.max_window_len);
    defer allocator.free(window);

    // Writes into `out` fail only when it cannot grow.
    if (huffman_only) {
        var comp = flate.Compress.Huffman.init(&out.writer, window, .gzip) catch return error.OutOfMemory;
        comp.writer.writeAll(data) catch return error.OutOfMemory;
        comp.finish() catch return error.OutOfMemory;
    } else {
        const comp = try allocator.create(flate.Compress);
        defer allocator.destroy(comp);
        comp.* = flate.Compress.init(&out.writer, window, .gzip, .level_3) catch return error.OutOfMemory;
        comp.writer.writeAll(data) catch return error.OutOfMemory;
        comp.finish() catch return error.OutOfMemory;
    }
    return out.toOwnedSlice();
}

test "gzipAlloc produces a valid gzip stream that round-trips in both modes" {
    const allocator = std.testing.allocator;
    var input_buf: std.Io.Writer.Allocating = .init(allocator);
    defer input_buf.deinit();
    for (0..64) |_| try input_buf.writer.writeAll("The pizza arrived cold and an hour late. ");
    const input = input_buf.written();

    for ([_]bool{ false, true }) |huffman_only| {
        const compressed = try gzipAlloc(allocator, input, huffman_only);
        defer allocator.free(compressed);

        try std.testing.expect(compressed.len < input.len);
        try std.testing.expectEqualSlices(u8, &.{ 0x1f, 0x8b }, compressed[0..2]);

        var in: std.Io.Reader = .fixed(compressed);
        var window: [std.compress.flate.max_window_len]u8 = undefined;
        var decomp: std.compress.flate.Decompress = .init(&in, .gzip, &window);
        var out: std.Io.Writer.Allocating = .init(allocator);
        defer out.deinit();
        _ = try decomp.reader.streamRemaining(&out.writer);

        try std.testing.expectEqualStrings(input, out.written());
    }
}

/// JSON-encode a request body the way every provider expects it: optional
/// fields set to null are omitted rather than sent as `null`.
fn encodeBody(allocator: std.mem.Allocator, body: anytype) std.mem.Allocator.Error![]u8 {
    return json.stringifyAlloc(allocator, body, .{ .emit_null_optional_fields = false });
}

/// Server-provided retry hint from a response head: `Retry-After-Ms`
/// (milliseconds, Anthropic) wins over the standard `Retry-After` (seconds).
/// Parsed and clamped by `retry.parseRetryAfter`; null when absent or
/// unparseable (e.g. the HTTP-date form).
fn retryAfterFromHead(head: std.http.Client.Response.Head) ?u32 {
    var seconds_hint: ?u32 = null;
    var it = head.iterateHeaders();
    while (it.next()) |h| {
        if (std.ascii.eqlIgnoreCase(h.name, "retry-after-ms")) {
            if (retry.parseRetryAfter(h.value, .milliseconds)) |ms| return ms;
        } else if (seconds_hint == null and std.ascii.eqlIgnoreCase(h.name, "retry-after")) {
            seconds_hint = retry.parseRetryAfter(h.value, .seconds);
        }
    }
    return seconds_hint;
}

/// The server's `X-Should-Retry` verdict, as the official Anthropic and
/// OpenAI SDKs read it: `true` retries any failed status, `false` none.
fn shouldRetryFromHead(head: std.http.Client.Response.Head) ?bool {
    var it = head.iterateHeaders();
    while (it.next()) |h| {
        if (!std.ascii.eqlIgnoreCase(h.name, "x-should-retry")) continue;
        if (std.mem.eql(u8, h.value, "true")) return true;
        if (std.mem.eql(u8, h.value, "false")) return false;
    }
    return null;
}

/// Read from a response head before its body, while its bytes are valid.
const HeadHints = struct {
    retry_after_ms: ?u32 = null,
    should_retry: ?bool = null,
    /// Headers to copy into `captured`; empty copies nothing.
    names: []const []const u8 = &.{},
    captured: CapturedHeaders = .{},

    fn read(self: *HeadHints, allocator: std.mem.Allocator, head: std.http.Client.Response.Head) std.mem.Allocator.Error!void {
        self.retry_after_ms = retryAfterFromHead(head);
        self.should_retry = shouldRetryFromHead(head);
        if (self.names.len == 0) return;
        const captured: CapturedHeaders = try .fromHead(allocator, self.names, head);
        self.captured.deinit(allocator);
        self.captured = captured;
    }
};

/// `fetchInterruptible` plus `hints` and an optional `deadline` after which
/// the exchange fails with `error.Timeout` (see `Watchdog`).
fn fetchCapturingHead(
    allocator: std.mem.Allocator,
    client: *std.http.Client,
    options: std.http.Client.FetchOptions,
    response_writer: *std.Io.Writer,
    interrupt: ?*Interrupt,
    deadline: ?Deadline,
    hints: *HeadHints,
) std.http.Client.FetchError!std.http.Status {
    return reconnectOnStale(std.http.Client.FetchError!std.http.Status, interrupt, fetchOnce, .{ allocator, client, options, response_writer, interrupt, deadline, hints });
}

fn fetchOnce(
    allocator: std.mem.Allocator,
    client: *std.http.Client,
    options: std.http.Client.FetchOptions,
    response_writer: *std.Io.Writer,
    interrupt: ?*Interrupt,
    deadline: ?Deadline,
    hints: *HeadHints,
) std.http.Client.FetchError!std.http.Status {
    const uri = switch (options.location) {
        .url => |u| try std.Uri.parse(u),
        .uri => |u| u,
    };
    const method: std.http.Method = options.method orelse
        if (options.payload != null) .POST else .GET;
    // RedirectBehavior's integer value is the max redirect count: GET follows up
    // to 3 (matching std.http.Client.fetch), payload requests leave it unhandled.
    const redirect_behavior: std.http.Client.Request.RedirectBehavior = options.redirect_behavior orelse
        if (options.payload == null) @fromBackingInt(3) else .unhandled;

    // Ask for an uncompressed body unless the caller chose an encoding. std's
    // Request.deinit pools a connection only once its reader is `.ready`, and
    // reading a gzip body through the decompressor stops short of that, so
    // every call would open a new connection and pay its TLS handshake again.
    // API replies are small JSON, so compression saves next to nothing.
    var headers = options.headers;
    if (headers.accept_encoding == .default) headers.accept_encoding = .{ .override = "identity" };

    var req = try client.request(method, uri, .{
        .redirect_behavior = redirect_behavior,
        .headers = headers,
        .extra_headers = options.extra_headers,
        .privileged_headers = options.privileged_headers,
        .keep_alive = options.keep_alive,
    });
    defer req.deinit();

    // Arm the interrupt with this connection's stream around the send/receive, and
    // poison the connection on any failed exchange (including an interrupt-
    // induced read error) so `req.deinit` drops the socket instead of pooling
    // one with unknown framing.
    var guard = armInterrupt(interrupt, &req);
    defer guard.deinit();
    errdefer guard.poison();

    if (deadline) |d| d.watchdog.arm(&req, d.timeout_ms);
    defer if (deadline) |d| if (d.watchdog.disarm()) guard.poison();

    const status = exchange(allocator, &req, redirect_behavior, options, response_writer, hints) catch |err| {
        if (deadline) |d| if (d.watchdog.isFired()) return error.Timeout;
        return err;
    };
    // A shutdown mid-body can also end it "cleanly": std's Content-Length
    // reader takes the EOF that follows as the end of the body, which would
    // then be returned truncated.
    if (deadline) |d| if (d.watchdog.isFired()) return error.Timeout;
    return status;
}

/// The send/receive half of `fetchOnce`, split out so its
/// caller can map any failure that lands while the watchdog has fired to
/// `error.Timeout`.
fn exchange(
    allocator: std.mem.Allocator,
    req: *std.http.Client.Request,
    redirect_behavior: std.http.Client.Request.RedirectBehavior,
    options: std.http.Client.FetchOptions,
    response_writer: *std.Io.Writer,
    hints: *HeadHints,
) std.http.Client.FetchError!std.http.Status {
    const own_redirect_buffer = redirect_behavior != .unhandled and options.redirect_buffer == null;
    const redirect_buffer: []u8 = if (redirect_behavior == .unhandled) &.{} else options.redirect_buffer orelse try allocator.alloc(u8, 8 * 1024);
    defer if (own_redirect_buffer) allocator.free(redirect_buffer);

    var response = try sendReceiveHead(req, options.payload, redirect_buffer);
    try hints.read(allocator, response.head);

    const decompress_buffer: []u8 = switch (response.head.content_encoding) {
        .identity => &.{},
        .zstd => options.decompress_buffer orelse try allocator.alloc(u8, std.compress.zstd.default_window_len),
        .deflate, .gzip => options.decompress_buffer orelse try allocator.alloc(u8, std.compress.flate.max_window_len),
        .compress => return error.UnsupportedCompressionMethod,
    };
    defer if (options.decompress_buffer == null and decompress_buffer.len > 0) allocator.free(decompress_buffer);

    var transfer_buffer: [4096]u8 = undefined;
    var decompress: std.http.Decompress = undefined;
    const reader = response.readerDecompressing(&transfer_buffer, &decompress, decompress_buffer);

    _ = reader.streamRemaining(response_writer) catch |err| switch (err) {
        // A transport failure mid-body leaves `bodyErr` null: std records only
        // framing errors there. It stays generic rather than going through
        // `readError`, because a reset here is not a stale socket -- the server
        // has the request -- and must not be resent by `reconnectOnStale`.
        error.ReadFailed => return response.bodyErr() orelse error.ReadFailed,
        else => |e| return e,
    };

    return response.head.status;
}

/// A request attempt's failure on a pooled keep-alive socket the server closed
/// while idle: the peer closed or reset the connection before any response
/// head (`sendReceiveHead` produces exactly these then). The request never
/// reached the server and nothing has been delivered.
fn isStaleConnection(err: anyerror) bool {
    return err == error.HttpConnectionClosing or err == error.ConnectionResetByPeer;
}

/// Run one request attempt, `@call(.auto, attempt, args)` returning `R`, and on a stale
/// pooled socket run it once more on a fresh connection, immediately and
/// whatever the caller's `RetryPolicy`. A stale socket says nothing about the
/// server's health: without this, a long-lived client with
/// `RetryPolicy.disabled` fails the first call after every idle gap, and one
/// with backoff sleeps a second to save a handshake. Once only, because a
/// fresh connection failing the same way is the server, and surfaces. Not
/// after a user interrupt, whose aborted read looks the same.
fn reconnectOnStale(
    comptime R: type,
    interrupt: ?*Interrupt,
    comptime attempt: anytype,
    args: anytype,
) R {
    return @call(.auto, attempt, args) catch |err| {
        if (!isStaleConnection(err)) return err;
        if (interrupt) |it| if (it.isFired()) return err;
        return @call(.auto, attempt, args);
    };
}

const SendReceiveHeadError = std.Io.Writer.Error || std.http.Client.Request.ReceiveHeadError || error{ConnectionResetByPeer};

/// Send `req` with `payload` (bodiless when null) and wait for the response
/// head. std.http reports a failed send or head read only as `WriteFailed` /
/// `ReadFailed`, leaving the cause on the connection; when the cause is the
/// peer having closed or reset the socket it surfaces here as
/// `ConnectionResetByPeer` or `HttpConnectionClosing`, so `isStaleConnection`
/// can see it. Anything else keeps the generic error.
fn sendReceiveHead(
    req: *std.http.Client.Request,
    payload: ?[]const u8,
    redirect_buffer: []u8,
) SendReceiveHeadError!std.http.Client.Response {
    send(req, payload) catch return writeError(req.connection.?);
    return req.receiveHead(redirect_buffer) catch |err| switch (err) {
        error.ReadFailed => readError(req.connection.?),
        error.WriteFailed => writeError(req.connection.?),
        else => |e| e,
    };
}

fn send(req: *std.http.Client.Request, payload: ?[]const u8) std.Io.Writer.Error!void {
    const p = payload orelse return req.sendBodiless();
    req.transfer_encoding = .{ .content_length = p.len };
    var body = try req.sendBodyUnflushed(&.{});
    try body.writer.writeAll(p);
    try body.end();
    try req.connection.?.flush();
}

fn writeError(connection: *std.http.Client.Connection) SendReceiveHeadError {
    const err = connection.stream_writer.err orelse return error.WriteFailed;
    if (!canResend(err)) return error.WriteFailed;
    log.info("sending the request failed ({s}); trying once more on a new connection", .{@errorName(err)});
    return error.ConnectionResetByPeer;
}

/// Whether a socket write error means the request can go again on a new
/// connection: any but a cancel. A send that failed never delivered the whole
/// request, so the server can't have acted on it. On a pooled keep-alive socket
/// the cause is nearly always the socket having died while idle, and how it
/// died shows in many ways: the peer closed it (EPIPE) or reset it, the OS gave
/// up on it (ETIMEDOUT) or lost its route (a phone that slept, or changed
/// networks), and errnos std doesn't map arrive as `Unexpected`, such as the
/// ECONNABORTED of a socket the OS destroyed (Linux's SOCK_DESTROY, as when a
/// VPN reconnects). If the network really is down, the new connect says so.
fn canResend(err: std.Io.net.Stream.Writer.Error) bool {
    return err != error.Canceled;
}

fn readError(connection: *std.http.Client.Connection) SendReceiveHeadError {
    return switch (connection.getReadError() orelse return error.ReadFailed) {
        error.ConnectionResetByPeer => error.ConnectionResetByPeer,
        // A TLS peer that closed without close_notify, which std cannot tell
        // apart from a head cut short; plain TCP reports the former as
        // HttpConnectionClosing, the shape of an idle keep-alive close.
        error.TlsConnectionTruncated => error.HttpConnectionClosing,
        // Windows reports a pooled socket the server closed while idle as
        // STATUS_LOCAL_DISCONNECT (Winsock's WSAECONNABORTED), which std's
        // netReadWindows does not map, so it arrives as Unexpected with the
        // status discarded. Treat it as the reset it is.
        error.Unexpected => if (builtin.os.tag == .windows) error.ConnectionResetByPeer else error.ReadFailed,
        else => error.ReadFailed,
    };
}

/// Error set returned by `streamSse`. Each streaming provider's
/// `StreamError` is a superset (it adds `MissingApiKey`, which callers
/// check before streaming).
pub const SseError = error{
    ApiError,
    InvalidSseData,
} || std.http.Client.RequestError || std.http.Client.Request.ReceiveHeadError ||
    std.Io.Writer.Error || std.Io.Reader.DelimiterError ||
    std.json.ParseError(std.json.Scanner) || std.mem.Allocator.Error || std.Uri.ParseError;

/// What a `streamLines` framer decides to do with one transport line.
const LineFrame = union(enum) {
    skip,
    stop,
    parse: []const u8,
};

fn frameSse(line: []const u8) LineFrame {
    if (line.len == 0) return .skip;
    // `event:` lines carry only the type, which the data JSON repeats.
    if (std.mem.startsWith(u8, line, "event: ")) return .skip;
    if (!std.mem.startsWith(u8, line, "data: ")) return .skip;
    const json_data = line["data: ".len..];
    if (json_data.len == 0) return .skip;
    // OpenAI terminates with a `[DONE]` sentinel; others just EOF.
    if (std.mem.eql(u8, json_data, "[DONE]")) return .stop;
    return .{ .parse = json_data };
}

/// Drops one leading UTF-8 BOM, which WHATWG SSE parsing ignores.
fn stripBom(line: []const u8) []const u8 {
    return if (std.mem.startsWith(u8, line, "\u{FEFF}")) line[3..] else line;
}

fn frameNdjson(line: []const u8) LineFrame {
    if (line.len == 0) return .skip;
    return .{ .parse = line };
}

/// One attempt of `Transport.streamLines`: opens the request, arms the
/// interrupt around the blocking read, checks status, then runs each
/// `\n`-delimited, `\r`-trimmed line through `frame` — skipping, stopping, or
/// parsing it as `EventT` and handing the value to `callback` — until the body
/// ends. A non-2xx status or an in-band error event is recorded in
/// `transport.last_error` before returning `error.ApiError`, as in
/// `Transport.fetchJson`.
///
/// Requests `identity` encoding: the line reader does not decompress, so a
/// gzip'd body would arrive as unparseable bytes.
fn streamLinesOnce(
    transport: *Transport,
    url: []const u8,
    extra_headers: []const std.http.Header,
    payload: []const u8,
    comptime EventT: type,
    context: anytype,
    callback: *const fn (@TypeOf(context), EventT) void,
    comptime frame: fn ([]const u8) LineFrame,
) SseError!void {
    const allocator = transport.allocator;
    const uri = try std.Uri.parse(url);
    var req = try transport.httpClient().request(.POST, uri, .{
        .extra_headers = extra_headers,
        .headers = .{
            .content_type = .{ .override = "application/json" },
            .accept_encoding = .{ .override = "identity" },
        },
        .redirect_behavior = .init(5),
    });
    defer req.deinit();

    // Let a SIGINT abort the blocking read; poison the connection on any
    // failed/aborted exchange so it isn't pooled with unknown framing.
    var guard = armInterrupt(transport.interrupt, &req);
    defer guard.deinit();
    errdefer guard.poison();

    var redirect_buf: [0]u8 = undefined;
    var response = try sendReceiveHead(&req, payload, &redirect_buf);
    try transport.captureHead(response.head);

    const transfer_buf = try allocator.alloc(u8, 256 * 1024);
    defer allocator.free(transfer_buf);
    const reader = response.reader(transfer_buf);

    const status_code: u10 = @backingInt(response.head.status);
    if (status_code < 200 or status_code >= 300) {
        // Read the error body so the failure carries a message, not just a status.
        var body: std.Io.Writer.Allocating = .init(allocator);
        defer body.deinit();
        _ = reader.streamRemaining(&body.writer) catch {};
        transport.setErrorDetail(status_code, body.written());
        return error.ApiError;
    }

    // One arena for every event, reset after each callback: a long stream of
    // small deltas reuses the same memory instead of a heap arena per event.
    var event_arena: std.heap.ArenaAllocator = .init(allocator);
    defer event_arena.deinit();

    var first_line = true;
    while (true) {
        _ = event_arena.reset(.retain_capacity);
        var line: []const u8 = reader.takeDelimiter('\n') catch |err| switch (err) {
            error.StreamTooLong => return error.InvalidSseData,
            error.ReadFailed => {
                guard.poison();
                return;
            },
        } orelse return;
        if (first_line) {
            first_line = false;
            line = stripBom(line);
        }

        const json_data = switch (frame(std.mem.trimEnd(u8, line, "\r"))) {
            .skip => continue,
            .stop => return,
            .parse => |d| d,
        };

        if (isStreamError(allocator, json_data)) {
            transport.setErrorDetail(status_code, json_data);
            return error.ApiError;
        }

        const event = std.json.parseFromSliceLeaky(EventT, event_arena.allocator(), json_data, .{ .ignore_unknown_fields = true }) catch |err| {
            log.err("stream: failed to parse chunk: {}", .{err});
            transport.setUnparsedDetail(status_code, err, json_data);
            return error.InvalidSseData;
        };
        callback(context, event);
    }
}

/// Whether a stream event reports a failure in-band after a 2xx head:
/// `{"error":{...}}` (Gemini, OpenAI and compatible gateways), Anthropic's
/// `{"type":"error","error":{...}}`, or Ollama's `{"error":"..."}`.
fn isStreamError(allocator: std.mem.Allocator, data: []const u8) bool {
    if (std.mem.find(u8, data, "\"error\"") == null) return false;
    const parsed = std.json.parseFromSlice(std.json.Value, allocator, data, .{}) catch return false;
    defer parsed.deinit();
    if (parsed.value != .object) return false;
    const err = parsed.value.object.get("error") orelse return false;
    return err == .object or err == .string;
}

/// An owned copy of the message in a JSON error body: `error.message` (OpenAI,
/// Anthropic, Gemini), or FastAPI's `detail` as a string, as an object's
/// `message` (TypeSafe), or as a validation list's first `msg`. Null if absent
/// or unparseable. Caller frees the result with `allocator`.
pub fn extractErrorMessage(allocator: std.mem.Allocator, body: []const u8) ?[]u8 {
    const parsed = std.json.parseFromSlice(std.json.Value, allocator, body, .{}) catch return null;
    defer parsed.deinit();
    if (parsed.value != .object) return null;
    const root = parsed.value.object;
    const msg = if (root.get("error")) |err|
        stringField(err, "message")
    else if (root.get("detail")) |detail| switch (detail) {
        .string => |s| s,
        .object => stringField(detail, "message"),
        .array => |list| if (list.items.len > 0) stringField(list.items[0], "msg") else null,
        else => null,
    } else if (stringField(parsed.value, "object")) |object|
        // Mistral
        if (std.mem.eql(u8, object, "error")) stringField(parsed.value, "message") else null
    else
        null;
    return allocator.dupe(u8, msg orelse return null) catch null;
}

fn stringField(value: std.json.Value, name: []const u8) ?[]const u8 {
    if (value != .object) return null;
    const field = value.object.get(name) orelse return null;
    return if (field == .string) field.string else null;
}

test "extractErrorMessage reads each provider's error shape" {
    const cases = [_]struct { body: []const u8, want: ?[]const u8 }{
        .{ .body = "{\"error\":{\"message\":\"bad key\",\"type\":\"auth\"}}", .want = "bad key" },
        .{ .body = "{\"detail\":{\"error_type\":\"authentication_error\",\"message\":\"Cannot authenticate\"}}", .want = "Cannot authenticate" },
        .{ .body = "{\"detail\":[{\"type\":\"missing\",\"loc\":[\"body\",\"model\"],\"msg\":\"Field required\"}]}", .want = "Field required" },
        .{ .body = "{\"detail\":\"Not Found\"}", .want = "Not Found" },
        .{ .body = "{\"object\":\"error\",\"message\":\"reasoning_effort is not enabled for this model\",\"code\":\"3051\"}", .want = "reasoning_effort is not enabled for this model" },
        .{ .body = "{\"object\":\"chat.completion\",\"message\":\"hi\"}", .want = null },
        .{ .body = "{\"detail\":[]}", .want = null },
        .{ .body = "{\"error\":\"plain\"}", .want = null },
        .{ .body = "<html>502</html>", .want = null },
    };
    for (cases) |case| {
        const got = extractErrorMessage(std.testing.allocator, case.body);
        defer if (got) |g| std.testing.allocator.free(g);
        if (case.want) |want| {
            try std.testing.expectEqualStrings(want, got orelse return error.TestExpectedMessage);
        } else {
            try std.testing.expect(got == null);
        }
    }
}

test "isUsableIp6Source rejects link-local and loopback sources" {
    const parse = std.Io.net.IpAddress.parse;
    try std.testing.expect(!isUsableIp6Source(try parse("fe80::601e:cc94:a6d0:94e9", 0)));
    try std.testing.expect(!isUsableIp6Source(try parse("::1", 0)));
    try std.testing.expect(!isUsableIp6Source(try parse("192.168.1.36", 0)));
    try std.testing.expect(isUsableIp6Source(try parse("2a01:e0a:1ef:9a90::1", 0)));
}

test "addrConfigIo wraps only the lookup and is stable" {
    const io = std.testing.io;
    const wrapped = addrConfigIo(io);
    try std.testing.expectEqual(io.userdata, wrapped.userdata);
    try std.testing.expectEqual(addrConfigIo(io).vtable, wrapped.vtable);
    try std.testing.expectEqual(io.vtable.netConnectIp, wrapped.vtable.netConnectIp);
    try std.testing.expect(wrapped.vtable.netLookup == addrConfigNetLookup);
}

test "canResend: any failed send but a cancel" {
    try std.testing.expect(canResend(error.ConnectionResetByPeer));
    try std.testing.expect(canResend(error.SocketUnconnected));
    try std.testing.expect(canResend(error.ConnectionTimedOut));
    try std.testing.expect(canResend(error.NetworkUnreachable));
    try std.testing.expect(canResend(error.HostUnreachable));
    try std.testing.expect(canResend(error.NetworkDown));
    // An errno std doesn't map, such as ECONNABORTED for a socket the OS destroyed.
    try std.testing.expect(canResend(error.Unexpected));
    try std.testing.expect(canResend(error.SystemResources));
    try std.testing.expect(!canResend(error.Canceled));
}

test "ErrorDetail.dupe outlives the original" {
    var detail: ErrorDetail = .{};
    detail.set(std.testing.allocator, 401, "{\"detail\":{\"message\":\"nope\"}}");
    const copy = try detail.dupe(std.testing.allocator);
    defer std.testing.allocator.free(copy.message.?);
    detail.deinit(std.testing.allocator);
    try std.testing.expectEqual(401, copy.status);
    try std.testing.expectEqualStrings("nope", copy.message.?);
}

test "setUnparsedDetail records the error and the head of the body" {
    var transport: Transport = .init(std.testing.io, std.testing.allocator, .{});
    defer transport.deinit();
    const body: [400]u8 = @splat('x');
    transport.setUnparsedDetail(200, error.UnexpectedToken, &body);
    try std.testing.expectEqual(200, transport.last_error.status);
    const message = transport.last_error.message.?;
    try std.testing.expect(std.mem.startsWith(u8, message, "unexpected response (UnexpectedToken): xxx"));
    try std.testing.expectEqual("unexpected response (UnexpectedToken): ".len + 256, message.len);
}

test "stripBom drops one leading BOM" {
    try std.testing.expectEqualStrings("data: {}", stripBom("\u{FEFF}data: {}"));
    try std.testing.expectEqualStrings("\u{FEFF}data: {}", stripBom("\u{FEFF}\u{FEFF}data: {}"));
    try std.testing.expectEqualStrings("data: {}", stripBom("data: {}"));
}

test "frameSse skips an event with no data" {
    try std.testing.expect(frameSse("data: ") == .skip);
    try std.testing.expect(frameSse("event: ping") == .skip);
    try std.testing.expect(frameSse("data: [DONE]") == .stop);
    try std.testing.expectEqualStrings("{}", frameSse("data: {}").parse);
}

test "isStreamError recognizes each provider's in-band error" {
    const a = std.testing.allocator;
    try std.testing.expect(isStreamError(a, "{\"error\":{\"code\":500,\"message\":\"Internal error\",\"status\":\"INTERNAL\"}}"));
    try std.testing.expect(isStreamError(a, "{\"type\":\"error\",\"error\":{\"type\":\"overloaded_error\",\"message\":\"Overloaded\"}}"));
    try std.testing.expect(isStreamError(a, "{\"error\":\"model not found\"}"));
    try std.testing.expect(!isStreamError(a, "{\"choices\":[],\"error\":null}"));
    try std.testing.expect(!isStreamError(a, "{\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"\\\"error\\\"\"}]}}]}"));
    try std.testing.expect(!isStreamError(a, "{\"type\":\"content_block_delta\"}"));
}

/// Owns the parsed response and its backing memory.
/// Call `deinit()` when done to free all resources.
pub fn Response(comptime T: type) type {
    return struct {
        value: T,
        json_buf: std.Io.Writer.Allocating,
        parsed: std.json.Parsed(T),

        pub fn deinit(self: *@This()) void {
            self.parsed.deinit();
            self.json_buf.deinit();
        }
    };
}

/// Pagination options for list operations.
pub const ListOptions = struct {
    /// Maximum number of items to return per page.
    pageSize: ?i32 = null,
    /// Token from a previous response's `nextPageToken` to fetch the next page.
    pageToken: ?[]const u8 = null,
};

pub fn appendListParams(allocator: std.mem.Allocator, base_url: []const u8, options: ListOptions) ![]u8 {
    if (options.pageSize) |ps| {
        if (options.pageToken) |pt| {
            return allocator.print("{s}?pageSize={d}&pageToken={s}", .{ base_url, ps, pt });
        }
        return allocator.print("{s}?pageSize={d}", .{ base_url, ps });
    }
    if (options.pageToken) |pt| {
        return allocator.print("{s}?pageToken={s}", .{ base_url, pt });
    }
    return allocator.dupe(u8, base_url);
}

/// A loopback HTTP server socket, its URL, and a transport to reach it.
const Loopback = struct {
    server: std.Io.net.Server,
    url: []u8,
    /// Retries disabled. The timeout turns a reconnect that wrongly waits on
    /// a connection nobody accepts into an error instead of a hang.
    transport: Transport,

    fn init() !Loopback {
        const loopback: std.Io.net.IpAddress = try .parse("127.0.0.1", 0);
        var server = try loopback.listen(std.testing.io, .{});
        errdefer server.deinit(std.testing.io);
        return .{
            .server = server,
            .url = try std.testing.allocator.print("http://127.0.0.1:{d}/", .{server.socket.address.getPort()}),
            .transport = .init(std.testing.io, std.testing.allocator, .{ .retry_policy = .disabled, .request_timeout_ms = 2000 }),
        };
    }

    fn deinit(self: *Loopback) void {
        self.transport.deinit();
        std.testing.allocator.free(self.url);
        self.server.deinit(std.testing.io);
    }

    const Ok = struct { ok: bool };

    /// Serve one connection with `serveOnce(serve)` on a thread while `run`
    /// makes one call. A failed call may never have reached `accept`, so on
    /// error connect once to let the thread return: the join cannot hang.
    fn served(self: *Loopback, serve: Serve, comptime run: anytype, args: anytype) @typeInfo(@TypeOf(run)).@"fn".return_type.? {
        const thread = std.Thread.spawn(.{}, serveOnce, .{ &self.server, serve }) catch unreachable;
        defer thread.join();
        errdefer if (self.server.socket.address.connect(std.testing.io, .{ .mode = .stream })) |s| s.close(std.testing.io) else |_| {};
        return @call(.auto, run, args);
    }

    /// One JSON fetch.
    fn fetch(self: *Loopback, serve: Serve) FetchError!Response(Ok) {
        return self.served(serve, fetchOk, .{self});
    }

    fn fetchOk(self: *Loopback) FetchError!Response(Ok) {
        return self.transport.fetchJson(.{ .location = .{ .url = self.url } }, Ok);
    }

    /// One NDJSON stream; returns how many events reached the callback.
    fn stream(self: *Loopback, serve: Serve) SseError!u32 {
        return self.served(serve, streamOk, .{self});
    }

    fn streamOk(self: *Loopback) SseError!u32 {
        var events: u32 = 0;
        try self.transport.streamNdjson(self.url, &.{}, .{}, Ok, &events, countEvent);
        return events;
    }

    fn countEvent(events: *u32, _: Ok) void {
        events.* += 1;
    }

    /// One JSON POST, like every provider call.
    fn postOk(self: *Loopback) FetchError!Response(Ok) {
        return self.transport.postJson(self.url, &.{}, .{}, Ok);
    }
};

/// What `serveOnce` does with the one connection it accepts.
const Serve = enum {
    /// Answer one request with keep-alive, then close: the client is left
    /// holding a pooled socket the server has already closed.
    respond,
    /// Close without answering.
    hang_up,
    /// Send a head and part of the body, then close with the request still
    /// unread, which makes the kernel reset the connection mid-body.
    reset_mid_body,
    /// Send a head and part of the body, then hold the socket open, silent,
    /// until the client gives up.
    stall_mid_body,
    /// Answer two requests on the one connection, then close.
    respond_twice,
    /// Answer as a CDN fronting an API does: gzip and chunked when the request
    /// accepts gzip, plain otherwise.
    respond_negotiated,
    /// Answer one request with 200 if it carries `X-Extra: v`, else 400.
    respond_if_extra_header,
    /// Answer one request with 200 and a `Deprecation` header sent twice.
    respond_deprecated,
    /// Answer one request with 403, a JSON error and `X-Gateway-Error`.
    reject_with_gateway_error,
    /// Answer one request with 429 and `X-Should-Retry: false`, then close.
    refuse_final,
    /// Answer 400 with `X-Should-Retry: true`, then 200, on one connection.
    refuse_then_ok,
};

/// `{"ok":true}\n`, gzipped.
const ok_gzip = "\x1f\x8b\x08\x00\x00\x00\x00\x00\x02\xff\xab\x56\xca\xcf\x56\xb2\x2a\x29\x2a\x4d\xad\xe5\x02\x00\x88\x41\x7f\xc2\x0c\x00\x00\x00";

/// Test server half for the loopback tests: accept one connection and handle
/// it as `serve` says.
fn serveOnce(server: *std.Io.net.Server, serve: Serve) void {
    const io = std.testing.io;
    const stream = server.accept(io) catch return;
    defer stream.close(io);
    var write_buf: [256]u8 = undefined;
    var writer = stream.writer(io, &write_buf);
    switch (serve) {
        .hang_up => {},
        .reset_mid_body => {
            writer.interface.writeAll("HTTP/1.1 200 OK\r\nContent-Length: 100\r\n\r\n{") catch return;
            writer.interface.flush() catch return;
            // Let the client take the head before the reset discards it.
            io.sleep(.fromMilliseconds(50), .awake) catch {};
        },
        .stall_mid_body => {
            writer.interface.writeAll("HTTP/1.1 200 OK\r\nContent-Length: 100\r\n\r\n{") catch return;
            writer.interface.flush() catch return;
            // Returns once the client shuts its end down.
            var read_buf: [4096]u8 = undefined;
            var reader = stream.reader(io, &read_buf);
            _ = reader.interface.discardRemaining() catch {};
        },
        .respond => {
            var read_buf: [4096]u8 = undefined;
            var reader = stream.reader(io, &read_buf);
            var http_server: std.http.Server = .init(&reader.interface, &writer.interface);
            var request = http_server.receiveHead() catch return;
            request.respond("{\"ok\":true}\n", .{ .keep_alive = true }) catch return;
        },
        .respond_twice => {
            var read_buf: [4096]u8 = undefined;
            var reader = stream.reader(io, &read_buf);
            var http_server: std.http.Server = .init(&reader.interface, &writer.interface);
            for (0..2) |_| {
                var request = http_server.receiveHead() catch return;
                request.respond("{\"ok\":true}\n", .{ .keep_alive = true }) catch return;
            }
        },
        .respond_negotiated => {
            var read_buf: [4096]u8 = undefined;
            var reader = stream.reader(io, &read_buf);
            var http_server: std.http.Server = .init(&reader.interface, &writer.interface);
            var request = http_server.receiveHead() catch return;
            var gzip = false;
            var headers = request.iterateHeaders();
            while (headers.next()) |h| {
                if (std.ascii.eqlIgnoreCase(h.name, "accept-encoding") and std.mem.indexOf(u8, h.value, "gzip") != null) gzip = true;
            }
            const response = if (gzip)
                "HTTP/1.1 200 OK\r\nContent-Encoding: gzip\r\nTransfer-Encoding: chunked\r\n\r\n20\r\n" ++ ok_gzip ++ "\r\n0\r\n\r\n"
            else
                "HTTP/1.1 200 OK\r\nContent-Length: 12\r\n\r\n{\"ok\":true}\n";
            writer.interface.writeAll(response) catch return;
            writer.interface.flush() catch return;
            // Hold the socket open until the client has read the response.
            io.sleep(.fromMilliseconds(50), .awake) catch {};
        },
        .respond_if_extra_header => {
            var read_buf: [4096]u8 = undefined;
            var reader = stream.reader(io, &read_buf);
            var http_server: std.http.Server = .init(&reader.interface, &writer.interface);
            var request = http_server.receiveHead() catch return;
            var found = false;
            var headers = request.iterateHeaders();
            while (headers.next()) |h| {
                if (std.ascii.eqlIgnoreCase(h.name, "x-extra") and std.mem.eql(u8, h.value, "v")) found = true;
            }
            request.respond("{\"ok\":true}\n", .{ .status = if (found) .ok else .bad_request }) catch return;
        },
        .refuse_final, .refuse_then_ok => {
            var read_buf: [4096]u8 = undefined;
            var reader = stream.reader(io, &read_buf);
            var http_server: std.http.Server = .init(&reader.interface, &writer.interface);
            var request = http_server.receiveHead() catch return;
            const final = serve == .refuse_final;
            request.respond("{\"error\":{\"message\":\"no\"}}", .{
                .status = if (final) .too_many_requests else .bad_request,
                .keep_alive = !final,
                .extra_headers = &.{.{ .name = "X-Should-Retry", .value = if (final) "false" else "true" }},
            }) catch return;
            if (final) return;
            request = http_server.receiveHead() catch return;
            request.respond("{\"ok\":true}\n", .{ .keep_alive = true }) catch return;
        },
        .respond_deprecated, .reject_with_gateway_error => {
            var read_buf: [4096]u8 = undefined;
            var reader = stream.reader(io, &read_buf);
            var http_server: std.http.Server = .init(&reader.interface, &writer.interface);
            var request = http_server.receiveHead() catch return;
            if (serve == .respond_deprecated) {
                request.respond("{\"ok\":true}\n", .{ .extra_headers = &.{
                    .{ .name = "Deprecation", .value = "@1767225600" },
                    .{ .name = "Deprecation", .value = "@0" },
                } }) catch return;
            } else {
                request.respond("{\"error\":{\"message\":\"model access is off\"}}", .{
                    .status = .forbidden,
                    .extra_headers = &.{.{ .name = "X-Gateway-Error", .value = "llm_not_enabled" }},
                }) catch return;
            }
        },
    }
}

const gateway_headers: []const []const u8 = &.{ "deprecation", "x-gateway-error" };

test "capture_headers keeps the named headers of a successful JSON call" {
    var t: Loopback = try .init();
    defer t.deinit();
    t.transport.capture_headers = gateway_headers;

    var response = try t.served(.respond_deprecated, Loopback.postOk, .{&t});
    response.deinit();
    try std.testing.expectEqualStrings("@1767225600", t.transport.last_headers.get("Deprecation").?);
    try std.testing.expectEqual(null, t.transport.last_headers.get("x-gateway-error"));
    try std.testing.expectEqual(1, t.transport.last_headers.items.len);

    // A request that gets no head clears them. Windows can report the
    // hang-up as an abort rather than a clean close.
    if (t.fetch(.hang_up)) |r| {
        var unexpected = r;
        unexpected.deinit();
        return error.TestUnexpectedResult;
    } else |err| try std.testing.expect(isStaleConnection(err));
    try std.testing.expectEqual(0, t.transport.last_headers.items.len);
}

test "X-Should-Retry: false stops a retry on a retryable status" {
    var t: Loopback = try .init();
    defer t.deinit();
    t.transport.retry_policy = .{ .initial_backoff_ms = 1, .jitter = false };

    // A retry would reach no server and time out instead.
    try std.testing.expectError(error.ApiError, t.fetch(.refuse_final));
    try std.testing.expectEqual(429, t.transport.last_error.status);
}

test "X-Should-Retry: true retries any failed status" {
    var t: Loopback = try .init();
    defer t.deinit();
    t.transport.retry_policy = .{ .initial_backoff_ms = 1, .jitter = false };
    var response = try t.fetch(.refuse_then_ok);
    defer response.deinit();
    try std.testing.expect(response.value.ok);
}

test "a failed call keeps its captured headers" {
    var t: Loopback = try .init();
    defer t.deinit();
    t.transport.capture_headers = gateway_headers;

    try std.testing.expectError(error.ApiError, t.served(.reject_with_gateway_error, Loopback.postOk, .{&t}));
    try std.testing.expectEqual(403, t.transport.last_error.status);
    try std.testing.expectEqualStrings("model access is off", t.transport.last_error.message.?);
    try std.testing.expectEqualStrings("llm_not_enabled", t.transport.last_headers.get("X-Gateway-Error").?);
}

test "a failed stream keeps its captured headers" {
    // A loopback of its own: a failed call leaves a connection in the backlog.
    var t: Loopback = try .init();
    defer t.deinit();
    t.transport.capture_headers = gateway_headers;

    try std.testing.expectError(error.ApiError, t.stream(.reject_with_gateway_error));
    try std.testing.expectEqualStrings("llm_not_enabled", t.transport.last_headers.get("x-gateway-error").?);
}

test "streams capture headers, and nothing is kept unless named" {
    var t: Loopback = try .init();
    defer t.deinit();

    _ = try t.served(.respond_deprecated, Loopback.streamOk, .{&t});
    try std.testing.expectEqual(0, t.transport.last_headers.items.len);

    t.transport.capture_headers = gateway_headers;
    try std.testing.expectEqual(1, try t.served(.respond_deprecated, Loopback.streamOk, .{&t}));
    try std.testing.expectEqualStrings("@1767225600", t.transport.last_headers.get("deprecation").?);
}

test "extra_headers reach the server on JSON calls and streams" {
    var t: Loopback = try .init();
    defer t.deinit();
    t.transport.extra_headers = &.{.{ .name = "X-Extra", .value = "v" }};

    var response = try t.served(.respond_if_extra_header, Loopback.postOk, .{&t});
    response.deinit();
    try std.testing.expectEqual(1, try t.stream(.respond_if_extra_header));

    t.transport.extra_headers = &.{};
    try std.testing.expectError(error.ApiError, t.served(.respond_if_extra_header, Loopback.postOk, .{&t}));
}

test "a JSON call leaves its connection in the pool" {
    var t: Loopback = try .init();
    defer t.deinit();

    var response = try t.served(.respond_negotiated, Loopback.postOk, .{&t});
    defer response.deinit();
    try std.testing.expect(response.value.ok);
    try std.testing.expectEqual(1, t.transport.httpClient().connection_pool.free_len);
}

test "transports borrowing one client share its connection and leave it open" {
    var t: Loopback = try .init();
    defer t.deinit();

    // The server accepts one connection only, so the second call succeeds
    // only on the connection the first one left in the shared pool.
    const thread = try std.Thread.spawn(.{}, serveOnce, .{ &t.server, Serve.respond_twice });
    defer thread.join();
    errdefer if (t.server.socket.address.connect(std.testing.io, .{ .mode = .stream })) |c| c.close(std.testing.io) else |_| {};

    // Closed before the join, so a server still waiting on the pooled
    // connection for a second request returns.
    var shared = newClient(std.testing.io, std.testing.allocator);
    defer shared.deinit();

    const options: Transport.Options = .{ .retry_policy = .disabled, .request_timeout_ms = 2000, .http_client = &shared };
    t.transport.deinit();
    t.transport = .init(std.testing.io, std.testing.allocator, options);
    var other: Transport = .init(std.testing.io, std.testing.allocator, options);
    defer other.deinit();
    try std.testing.expectEqual(&shared, other.httpClient());

    var first = try t.transport.getJson(t.url, &.{}, Loopback.Ok);
    first.deinit();
    var second = try other.getJson(t.url, &.{}, Loopback.Ok);
    defer second.deinit();
    try std.testing.expect(second.value.ok);
    try std.testing.expectEqual(1, shared.connection_pool.free_len);
}

test "watchdog turns a stalled response into error.Timeout" {
    var t: Loopback = try .init();
    defer t.deinit();

    // Never accept: the kernel completes the handshake into the backlog and
    // buffers the request, so the client blocks in receiveHead until the
    // watchdog shuts the socket down.
    t.transport.request_timeout_ms = 50;
    try std.testing.expectError(error.Timeout, t.fetchOk());
    try std.testing.expectEqual(0, t.transport.httpClient().connection_pool.free_len);
}

test "watchdog times out a body that stalls midway, and its thread serves the next call" {
    var t: Loopback = try .init();
    defer t.deinit();

    // Head and part of the body, then the server holds the socket open past
    // the deadline: only the watchdog can end the body read.
    // Not through `served`: its unblocking connect after a failed call would
    // be accepted by the next call's server instead of that call's request.
    t.transport.request_timeout_ms = 100;
    const thread = try std.Thread.spawn(.{}, serveOnce, .{ &t.server, Serve.stall_mid_body });
    const stalled = t.fetchOk();
    thread.join();
    try std.testing.expectError(error.Timeout, stalled);
    try std.testing.expectEqual(0, t.transport.httpClient().connection_pool.free_len);
    const watchdog = t.transport.watchdog.?;

    // The same thread bounds the next call, which a fired deadline must not
    // carry over into, and which pools its connection.
    var response = try t.fetch(.respond_negotiated);
    defer response.deinit();
    try std.testing.expect(response.value.ok);
    try std.testing.expectEqual(watchdog, t.transport.watchdog.?);
    try std.testing.expectEqual(1, t.transport.httpClient().connection_pool.free_len);
}

test "a pooled socket the server closed while idle is reconnected despite RetryPolicy.disabled" {
    var t: Loopback = try .init();
    defer t.deinit();

    // The first call pools its socket; the server then closes it. The second
    // call picks the dead socket from the pool, and must reconnect to the next
    // `serveOnce` instead of failing with HttpConnectionClosing.
    var first = try t.fetch(.respond);
    first.deinit();
    var second = try t.fetch(.respond);
    defer second.deinit();
    try std.testing.expect(second.value.ok);
}

test "the stale-socket reconnect happens once, not again on a fresh connection" {
    var t: Loopback = try .init();
    defer t.deinit();

    var first = try t.fetch(.respond);
    first.deinit();

    // The pooled socket is dead and the reconnect's fresh connection is closed
    // unanswered too: that is the server, not a stale pool, so it surfaces.
    // A second reconnect would sit in the listen backlog until the timeout.
    // Windows can report the hang-up as an abort rather than a clean close;
    // either way it must surface instead of reconnecting again.
    if (builtin.os.tag == .windows) {
        const err = if (t.fetch(.hang_up)) |r| {
            var response = r;
            response.deinit();
            return error.TestUnexpectedResult;
        } else |err| err;
        try std.testing.expect(isStaleConnection(err));
    } else {
        try std.testing.expectError(error.HttpConnectionClosing, t.fetch(.hang_up));
    }
}

test "a stream on a pooled socket the server closed while idle is reconnected" {
    var t: Loopback = try .init();
    defer t.deinit();

    try std.testing.expectEqual(1, try t.stream(.respond));
    try std.testing.expectEqual(1, try t.stream(.respond));
}

test "a connection reset mid-body fails the call instead of panicking, and is not resent" {
    var t: Loopback = try .init();
    defer t.deinit();

    // A reconnect would wait on a connection nobody accepts until the timeout.
    try std.testing.expectError(error.ReadFailed, t.fetch(.reset_mid_body));
}

test "a fired interrupt aborts a call instead of retrying it" {
    var t: Loopback = try .init();
    defer t.deinit();

    // Never accept, as in the watchdog test: only the interrupt (or, if it
    // fails, the 2 s watchdog) can end the wait. Retries enabled, to show a
    // cancelled call is not retried.
    var interrupt: Interrupt = .{};
    interrupt.fire();
    t.transport.interrupt = &interrupt;
    t.transport.retry_policy = .{};

    if (t.fetchOk()) |r| {
        var response = r;
        response.deinit();
        return error.TestUnexpectedResult;
    } else |err| try std.testing.expect(err != error.Timeout);
    try std.testing.expect(t.transport.interrupted());
}

test "probeConnect: a listening port, a closed one, and a blackhole" {
    if (builtin.os.tag == .windows) return error.SkipZigTest;
    const io = std.testing.io;
    const localhost: std.Io.net.HostName = try .init("127.0.0.1");

    const loopback: std.Io.net.IpAddress = try .parse("127.0.0.1", 0);
    var server = try loopback.listen(io, .{});
    const port = server.socket.address.getPort();
    try probeConnect(io, localhost, port, 1000);
    server.deinit(io);
    try std.testing.expectError(error.ConnectionRefused, probeConnect(io, localhost, port, 1000));

    // Unrouted on most networks: SYNs vanish, or fail at once with no route.
    const start: std.Io.Clock.Timestamp = .now(io, .awake);
    probeConnect(io, try .init("10.255.255.1"), 80, 200) catch |err| switch (err) {
        error.ConnectTimeout, error.ConnectionRefused => {},
        else => return err,
    };
    try std.testing.expect(start.durationTo(.now(io, .awake)).raw.toMilliseconds() < 2000);
}
