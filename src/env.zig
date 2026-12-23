//! Environment variable lookup that works the same on every OS.

const std = @import("std");
const builtin = @import("builtin");

/// `Environ.getPosix` that also works on Windows, where std only offers a
/// WTF-16 lookup. There, values come from a WTF-8 copy of the process
/// environment, made again when the environment has changed since. A replaced
/// copy is never freed, so values live as long as getPosix ones do.
/// Returns null if the variable is unset. On Windows, if a new copy cannot be
/// allocated, the previous one is used, or null returned if there is none.
pub fn get(environ: std.process.Environ, key: []const u8) ?[:0]const u8 {
    if (comptime builtin.os.tag != .windows) return environ.getPosix(key);
    if (!environ.block.use_global) return null;
    const block = windows_env.current() orelse return null;
    return windows_env.lookup(block, key);
}

const windows_env = struct {
    // Both guarded by the PEB lock.
    var block: ?[*:0]const u8 = null;
    /// What `block` was made from.
    var source: []const u16 = &.{};

    fn current() ?[*:0]const u8 {
        const windows = std.os.windows;
        const peb = windows.peb();
        std.debug.assert(windows.ntdll.RtlEnterCriticalSection(peb.FastPebLock) == .SUCCESS);
        defer std.debug.assert(windows.ntdll.RtlLeaveCriticalSection(peb.FastPebLock) == .SUCCESS);

        const live = entries(peb.ProcessParameters.Environment);
        if (block) |b| if (std.mem.eql(u16, source, live)) return b;

        const allocator = std.heap.page_allocator;
        // On failure keep the previous copy: a stale value beats reporting a
        // variable that is set as unset. The next call tries again.
        const new_source = allocator.dupe(u16, live) catch return block;
        const new_block = toWtf8(allocator, peb.ProcessParameters.Environment) catch {
            allocator.free(new_source);
            return block;
        };
        allocator.free(source);
        source = new_source;
        block = new_block.ptr;
        return block;
    }

    /// The block without its final empty entry.
    fn entries(wblock: [*:0]const u16) []const u16 {
        var len: usize = 0;
        while (wblock[len] != 0) len += std.mem.len(wblock + len) + 1;
        return wblock[0..len];
    }

    /// Transcodes a Windows environment block ("k=v\0k=v\0\0") to WTF-8,
    /// keeping the NUL separators and the final empty entry.
    fn toWtf8(allocator: std.mem.Allocator, wblock: [*:0]const u16) ![:0]u8 {
        const wtf16 = entries(wblock);
        const out = try allocator.allocSentinel(u8, std.unicode.calcWtf8Len(wtf16), 0);
        _ = std.unicode.wtf16LeToWtf8(out, wtf16);
        return out;
    }

    /// Case-insensitive, like getWindows. Entries may start with '=' (the
    /// hidden per-drive "=C:" variables), so the separator search starts
    /// at index 1.
    fn lookup(wtf8_block: [*:0]const u8, key: []const u8) ?[:0]const u8 {
        if (key.len == 0 or std.mem.findScalar(u8, key[1..], '=') != null) return null;
        if (!std.unicode.wtf8ValidateSlice(key)) return null;
        var i: usize = 0;
        while (wtf8_block[i] != 0) {
            const entry = std.mem.span(wtf8_block + i);
            i += entry.len + 1;
            const eq = std.mem.findScalarPos(u8, entry, 1, '=') orelse continue;
            if (std.os.windows.eqlIgnoreCaseWtf8(key, entry[0..eq])) return entry[eq + 1 ..];
        }
        return null;
    }
};

test "get: windows environment block lookup" {
    // The Windows path reads the live PEB, so exercise the transcode and
    // lookup on a synthetic block, which runs on every target.
    const wblock = std.unicode.wtf8ToWtf16LeStringLiteral(
        "=C:=C:\\work\x00" ++
            "Path=C:\\bin\x00" ++
            "OPENAI_API_KEY=sk-\xc3\xa9\x00" ++
            "LONE=\xed\xa0\x80\x00" ++
            "EMPTY=\x00",
    );
    const block = try windows_env.toWtf8(std.testing.allocator, wblock);
    defer std.testing.allocator.free(block);

    try std.testing.expectEqualStrings("C:\\bin", windows_env.lookup(block, "PATH").?);
    try std.testing.expectEqualStrings("sk-\xc3\xa9", windows_env.lookup(block, "openai_api_key").?);
    // An unpaired surrogate is valid WTF-16 and comes back as WTF-8.
    try std.testing.expectEqualStrings("\xed\xa0\x80", windows_env.lookup(block, "LONE").?);
    try std.testing.expectEqualStrings("", windows_env.lookup(block, "EMPTY").?);
    try std.testing.expectEqualStrings("C:\\work", windows_env.lookup(block, "=C:").?);
    try std.testing.expect(windows_env.lookup(block, "MISSING") == null);
    try std.testing.expect(windows_env.lookup(block, "Pa=th") == null);
    try std.testing.expect(windows_env.lookup(block, "") == null);
}

test "get: windows reads the live process environment" {
    if (comptime builtin.os.tag != .windows) return error.SkipZigTest;
    // PATH is set in every process. The second lookup must return the same
    // memory: values point into the copy, nothing per call.
    const value = get(.{ .block = .global }, "PATH") orelse return error.SkipZigTest;
    try std.testing.expect(value.len > 0);
    try std.testing.expectEqual(value.ptr, get(.{ .block = .global }, "path").?.ptr);
    try std.testing.expect(get(.empty, "PATH") == null);
}

test "get: windows follows a change to the environment" {
    if (comptime builtin.os.tag != .windows) return error.SkipZigTest;
    const kernel32 = struct {
        const windows = std.os.windows;
        extern "kernel32" fn SetEnvironmentVariableW(name: [*:0]const u16, value: ?[*:0]const u16) callconv(.winapi) windows.BOOL;
    };
    const L = std.unicode.wtf8ToWtf16LeStringLiteral;
    const name = "ZENAI_ENV_TEST";

    try std.testing.expect(kernel32.SetEnvironmentVariableW(L(name), L("first")).toBool());
    defer _ = kernel32.SetEnvironmentVariableW(L(name), null);
    const first = get(.{ .block = .global }, name).?;
    try std.testing.expectEqualStrings("first", first);

    try std.testing.expect(kernel32.SetEnvironmentVariableW(L(name), L("second")).toBool());
    try std.testing.expectEqualStrings("second", get(.{ .block = .global }, name).?);
    // A value handed out earlier stays valid.
    try std.testing.expectEqualStrings("first", first);

    try std.testing.expect(kernel32.SetEnvironmentVariableW(L(name), null).toBool());
    try std.testing.expect(get(.{ .block = .global }, name) == null);
}
