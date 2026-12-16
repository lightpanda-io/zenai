const std = @import("std");
const jsonutil = @import("../json.zig");

// --- Enums ---

/// The service tier of a request. Known values are void tags; any value the
/// API adds later is preserved in `unknown` rather than failing the parse.
pub const ServiceTier = union(enum) {
    unspecified,
    flex,
    standard,
    priority,
    unknown: []const u8,

    pub const jsonParse = jsonutil.StringUnionMethods(@This()).jsonParse;
    pub const jsonStringify = jsonutil.StringUnionMethods(@This()).jsonStringify;
};

/// The harm category that a piece of content may be classified under. Known
/// values are void tags; any value the API adds later is preserved in
/// `unknown` rather than failing the parse.
pub const HarmCategory = union(enum) {
    HARM_CATEGORY_UNSPECIFIED,
    HARM_CATEGORY_HARASSMENT,
    HARM_CATEGORY_HATE_SPEECH,
    HARM_CATEGORY_SEXUALLY_EXPLICIT,
    HARM_CATEGORY_DANGEROUS_CONTENT,
    HARM_CATEGORY_CIVIC_INTEGRITY,
    /// Prompts designed to bypass safety filters.
    HARM_CATEGORY_JAILBREAK,
    unknown: []const u8,

    pub const jsonParse = jsonutil.StringUnionMethods(@This()).jsonParse;
    pub const jsonStringify = jsonutil.StringUnionMethods(@This()).jsonStringify;
};

/// The threshold for blocking content based on harm probability.
pub const HarmBlockThreshold = enum {
    /// The harm block threshold is unspecified.
    HARM_BLOCK_THRESHOLD_UNSPECIFIED,
    /// Block content with a low harm probability or higher.
    BLOCK_LOW_AND_ABOVE,
    /// Block content with a medium harm probability or higher.
    BLOCK_MEDIUM_AND_ABOVE,
    /// Block content with a high harm probability.
    BLOCK_ONLY_HIGH,
    /// Do not block any content, regardless of its harm probability.
    BLOCK_NONE,
    /// Turn off the safety filter entirely.
    OFF,
};

/// The probability level of harmful content. Known values are void tags; any
/// value the API adds later is preserved in `unknown` rather than failing the
/// parse.
pub const HarmProbability = union(enum) {
    HARM_PROBABILITY_UNSPECIFIED,
    NEGLIGIBLE,
    LOW,
    MEDIUM,
    HIGH,
    unknown: []const u8,

    pub const jsonParse = jsonutil.StringUnionMethods(@This()).jsonParse;
    pub const jsonStringify = jsonutil.StringUnionMethods(@This()).jsonStringify;
};

/// The severity level of harmful content. Known values are void tags; any value
/// the API adds later is preserved in `unknown` rather than failing the parse.
pub const HarmSeverity = union(enum) {
    HARM_SEVERITY_UNSPECIFIED,
    HARM_SEVERITY_NEGLIGIBLE,
    HARM_SEVERITY_LOW,
    HARM_SEVERITY_MEDIUM,
    HARM_SEVERITY_HIGH,
    unknown: []const u8,

    pub const jsonParse = jsonutil.StringUnionMethods(@This()).jsonParse;
    pub const jsonStringify = jsonutil.StringUnionMethods(@This()).jsonStringify;
};

/// The stage of the underlying model. Known values are void tags; any value the
/// API adds later is preserved in `unknown` rather than failing the parse.
pub const ModelStage = union(enum) {
    MODEL_STAGE_UNSPECIFIED,
    UNSTABLE_EXPERIMENTAL,
    EXPERIMENTAL,
    PREVIEW,
    STABLE,
    LEGACY,
    DEPRECATED,
    RETIRED,
    unknown: []const u8,

    pub const jsonParse = jsonutil.StringUnionMethods(@This()).jsonParse;
    pub const jsonStringify = jsonutil.StringUnionMethods(@This()).jsonStringify;
};

/// Current status of the model.
pub const ModelStatus = struct {
    /// A message explaining the model status.
    message: ?[]const u8 = null,
    /// The stage of the underlying model.
    modelStage: ?ModelStage = null,
    /// The time at which the model will be retired.
    retirementTime: ?[]const u8 = null,
};

/// The media resolution to use.
pub const MediaResolution = enum {
    MEDIA_RESOLUTION_UNSPECIFIED,
    LOW,
    MEDIUM,
    HIGH,
};

/// The reason why the model stopped generating tokens. Known values are void
/// tags; any value the API adds later is preserved in `unknown` rather than
/// failing the parse.
pub const FinishReason = union(enum) {
    FINISH_REASON_UNSPECIFIED,
    STOP,
    MAX_TOKENS,
    SAFETY,
    RECITATION,
    LANGUAGE,
    OTHER,
    BLOCKLIST,
    PROHIBITED_CONTENT,
    SPII, // Sensitive PII
    /// The generated function call is syntactically invalid and can't be parsed.
    MALFORMED_FUNCTION_CALL,
    /// The generated image potentially violates safety policies.
    IMAGE_SAFETY,
    /// The generated image may contain prohibited content.
    IMAGE_PROHIBITED_CONTENT,
    /// Image generation stopped for a reason not otherwise specified.
    IMAGE_OTHER,
    /// The model was expected to generate an image, but didn't.
    NO_IMAGE,
    /// The generated image may be a recitation from a source.
    IMAGE_RECITATION,
    /// The generated function call is semantically invalid, e.g. function
    /// calling is not enabled or the function is not declared.
    UNEXPECTED_TOOL_CALL,
    /// Model called too many tools consecutively, so the system exited execution.
    TOO_MANY_TOOL_CALLS,
    /// The request has at least one thought signature missing. Developer API only.
    MISSING_THOUGHT_SIGNATURE,
    /// The response was malformed.
    MALFORMED_RESPONSE,
    /// The request was filtered by an escalation rule. Developer API only.
    ESCALATION,
    /// The account is limited or disabled for Prohibited Use Policy
    /// violations. Developer API only.
    PUP_LIMITED_DISABLED,
    /// Hit the per-request token limit before generation completed; resume by
    /// sending the candidate's `continuationToken` in the next request.
    CONTINUATION,
    /// The response was blocked by Model Armor. Vertex AI only.
    MODEL_ARMOR,
    unknown: []const u8,

    pub const jsonParse = jsonutil.StringUnionMethods(@This()).jsonParse;
    pub const jsonStringify = jsonutil.StringUnionMethods(@This()).jsonStringify;
};

/// Function calling mode.
pub const FunctionCallingMode = enum {
    /// Mode is unspecified.
    MODE_UNSPECIFIED,
    /// Model decides whether to predict a function call or natural language response.
    AUTO,
    /// Model is constrained to always predict a function call only.
    ANY,
    /// Model will not predict any function call.
    NONE,
    /// Model may predict a function call or natural language response (validated).
    VALIDATED,
};

/// Data type of a schema field (subset of OpenAPI 3.0 types).
pub const SchemaType = enum {
    /// Not specified, should not be used.
    TYPE_UNSPECIFIED,
    /// OpenAPI string type.
    STRING,
    /// OpenAPI number type.
    NUMBER,
    /// OpenAPI integer type.
    INTEGER,
    /// OpenAPI boolean type.
    BOOLEAN,
    /// OpenAPI array type.
    ARRAY,
    /// OpenAPI object type.
    OBJECT,
};

/// Outcome of code execution. Known values are void tags; any value the API
/// adds later is preserved in `unknown` rather than failing the parse.
pub const Outcome = union(enum) {
    OUTCOME_UNSPECIFIED,
    OUTCOME_OK,
    OUTCOME_FAILED,
    OUTCOME_DEADLINE_EXCEEDED,
    unknown: []const u8,

    pub const jsonParse = jsonutil.StringUnionMethods(@This()).jsonParse;
    pub const jsonStringify = jsonutil.StringUnionMethods(@This()).jsonStringify;
};

/// Programming language for executable code.
pub const Language = enum {
    LANGUAGE_UNSPECIFIED,
    PYTHON,
};

/// The type of tool in a server-side tool call.
pub const ToolType = enum {
    TOOL_TYPE_UNSPECIFIED,
    /// Google Search web search.
    GOOGLE_SEARCH_WEB,
    /// Google Search image search.
    GOOGLE_SEARCH_IMAGE,
    /// URL context tool.
    URL_CONTEXT,
    /// Google Maps tool.
    GOOGLE_MAPS,
    /// File search tool.
    FILE_SEARCH,
    /// Media processing tool.
    MEDIA_PROCESSING,
};

/// The strategy the model uses to process a part's media. Only meaningful for
/// video parts; other parts ignore it.
pub const MediaProcessing = enum {
    /// The model's default processing strategy.
    MEDIA_PROCESSING_UNSPECIFIED,
    /// Fixed-rate frame extraction; all frames placed in context.
    STATIC,
    /// Model-driven dynamic navigation. Recommended for most use cases.
    AGENTIC,
    /// The server picks STATIC or AGENTIC for each video by its duration:
    /// short videos statically, long ones agentically.
    AUTO,
};

/// Request-level prefix caching mode.
pub const RequestCacheControlMode = enum {
    /// Set `mode` explicitly when `cacheControl` is provided.
    MODE_UNSPECIFIED,
    /// Disables cache writes for this request while still allowing cached reads.
    OFF,
};

/// Request-level prefix caching controls.
pub const RequestCacheControl = struct {
    mode: RequestCacheControlMode,
};

/// Audio transcription mode.
pub const AudioTranscriptionMode = enum {
    MODE_UNSPECIFIED,
    VERBATIM,
    /// Removes disfluencies and lightly cleans up and formats the text.
    /// Incompatible with timestamps and diarization.
    SMART,
};

// --- Core Types ---

/// A content blob containing raw bytes of a specific media type (images, audio, video).
pub const Blob = struct {
    /// The raw bytes of the data.
    data: ?[]const u8 = null,
    /// The IANA standard MIME type of the source data.
    mimeType: ?[]const u8 = null,
};

/// URI-based data pointing to a file in Google Cloud Storage.
pub const FileData = struct {
    /// The URI of the file.
    fileUri: ?[]const u8 = null,
    /// The IANA standard MIME type of the source data.
    mimeType: ?[]const u8 = null,
};

/// A predicted function call returned from the model.
pub const FunctionCall = struct {
    /// The unique ID of the function call.
    id: ?[]const u8 = null,
    /// The name of the function to call. Matches `FunctionDeclaration.name`.
    name: ?[]const u8 = null,
    /// The function parameters and values in JSON object format. Parsed
    /// responses hold `.value`.
    args: ?jsonutil.ValueOrText = null,
};

/// The result of a function call, to be sent back to the model.
pub const FunctionResponse = struct {
    /// The ID matching the corresponding `FunctionCall.id`.
    id: ?[]const u8 = null,
    /// The name of the function called. Matches `FunctionCall.name`.
    name: ?[]const u8 = null,
    /// The function response; Gemini requires a JSON object.
    response: ?ResponseBody = null,
};

/// A `FunctionResponse.response`. A tool's output is usually JSON text
/// already, so it is written verbatim rather than parsed into a tree and
/// re-encoded on every request that carries it.
pub const ResponseBody = union(enum) {
    value: std.json.Value,
    /// Valid JSON text: an object is written as is, any other value as
    /// `{"result":<json>}`.
    json: []const u8,
    /// Plain text, written as `{"result":"<text>"}`.
    text: []const u8,

    /// Classify a tool's output as JSON or plain text.
    pub fn fromToolOutput(allocator: std.mem.Allocator, content: []const u8) std.mem.Allocator.Error!ResponseBody {
        return if (try std.json.validate(allocator, content)) .{ .json = content } else .{ .text = content };
    }

    pub fn jsonStringify(self: ResponseBody, w: *std.json.Stringify) std.json.Stringify.Error!void {
        switch (self) {
            .value => |v| try w.write(v),
            .json => |j| {
                const t = std.mem.trim(u8, j, " \t\r\n");
                if (t[0] == '{') return w.print("{s}", .{t});
                try w.beginObject();
                try w.objectField("result");
                try w.print("{s}", .{t});
                try w.endObject();
            },
            .text => |t| {
                try w.beginObject();
                try w.objectField("result");
                try w.write(t);
                try w.endObject();
            },
        }
    }

    pub fn jsonParse(allocator: std.mem.Allocator, source: anytype, options: std.json.ParseOptions) !ResponseBody {
        return .{ .value = try std.json.innerParse(std.json.Value, allocator, source, options) };
    }

    pub fn jsonParseFromValue(allocator: std.mem.Allocator, source: std.json.Value, options: std.json.ParseOptions) !ResponseBody {
        return .{ .value = try std.json.innerParseFromValue(std.json.Value, allocator, source, options) };
    }
};

test "ResponseBody writes tool output without re-parsing it" {
    const cases = [_]struct { in: []const u8, want: []const u8 }{
        .{ .in = " {\"a\": 1}\n", .want = "{\"a\": 1}" },
        .{ .in = "[1,2]", .want = "{\"result\":[1,2]}" },
        .{ .in = "plain \"text\"", .want = "{\"result\":\"plain \\\"text\\\"\"}" },
    };
    for (cases) |c| {
        const body = try ResponseBody.fromToolOutput(std.testing.allocator, c.in);
        const out = try std.json.Stringify.valueAlloc(std.testing.allocator, body, .{});
        defer std.testing.allocator.free(out);
        try std.testing.expectEqualStrings(c.want, out);
    }
}

/// Model-generated code that is intended to be executed.
/// Only generated when using the `CodeExecution` tool.
pub const ExecutableCode = struct {
    /// The code to be executed.
    code: ?[]const u8 = null,
    /// Programming language of the code.
    language: ?Language = null,
    /// Unique identifier of the `ExecutableCode` part. The server returns the
    /// matching `CodeExecutionResult` with the same `id`.
    id: ?[]const u8 = null,
};

/// Result of executing the `ExecutableCode`.
pub const CodeExecutionResult = struct {
    /// Outcome of the code execution.
    outcome: ?Outcome = null,
    /// Contains stdout when successful, stderr or other description otherwise.
    output: ?[]const u8 = null,
    /// Identifier of the `ExecutableCode` part this result is for.
    id: ?[]const u8 = null,
};

/// A predicted server-side tool call returned from the model.
/// The client is NOT expected to execute this — it is echoed back along with
/// the corresponding `ToolResponse` in a subsequent turn.
pub const ToolCall = struct {
    /// Unique identifier of the tool call.
    id: ?[]const u8 = null,
    /// The type of tool that was called.
    toolType: ?ToolType = null,
    /// The tool call arguments.
    args: ?std.json.Value = null,
    /// The name of the tool that was called. Gemini Developer API only:
    /// Vertex AI rejects it.
    toolName: ?[]const u8 = null,
};

/// The output from a server-side `ToolCall` execution.
pub const ToolResponse = struct {
    /// Identifier of the tool call this response is for.
    id: ?[]const u8 = null,
    /// The type of tool that was called.
    toolType: ?ToolType = null,
    /// The tool response.
    response: ?std.json.Value = null,
};

/// Information about a single recognized word in an audio transcription.
pub const WordInfo = struct {
    /// Transcript of the word.
    word: ?[]const u8 = null,
    /// Start offset in time of the word relative to the start of the audio.
    startOffset: ?[]const u8 = null,
    /// End offset in time of the word relative to the start of the audio.
    endOffset: ?[]const u8 = null,
};

/// Audio transcription of a part (output only).
pub const Transcription = struct {
    /// Transcription text.
    text: ?[]const u8 = null,
    /// Indicates the end of the transcription.
    finished: ?bool = null,
    /// The BCP-47 language code of the transcription.
    languageCode: ?[]const u8 = null,
    /// A label identifying the speaker of this audio segment (e.g. "spk_1").
    speakerLabel: ?[]const u8 = null,
    /// Detailed word-level transcriptions and timing details.
    words: ?[]const WordInfo = null,
};

/// A datatype containing media content. Exactly one field within a Part should be set.
pub const Part = struct {
    /// Text content.
    text: ?[]const u8 = null,
    /// Inline media bytes (images, audio, video).
    inlineData: ?Blob = null,
    /// URI-based file reference (e.g. Google Cloud Storage).
    fileData: ?FileData = null,
    /// A predicted function call returned from the model.
    functionCall: ?FunctionCall = null,
    /// The result of a function execution, to be sent back to the model.
    functionResponse: ?FunctionResponse = null,
    /// Code generated by the model that is intended to be executed.
    executableCode: ?ExecutableCode = null,
    /// The result of executing the `ExecutableCode`.
    codeExecutionResult: ?CodeExecutionResult = null,
    /// If true, marks this part as model reasoning/thinking (not final output).
    thought: ?bool = null,
    /// An opaque signature for the thought so it can be reused in subsequent requests.
    thoughtSignature: ?[]const u8 = null,
    /// Video metadata for video content (frame rate, clipping).
    videoMetadata: ?VideoMetadata = null,
    /// Document preprocessing options, for a document in `inlineData` or `fileData`.
    documentMetadata: ?DocumentMetadata = null,
    /// Spreadsheet preprocessing options, for a spreadsheet in `inlineData` or `fileData`.
    spreadsheetMetadata: ?SpreadsheetMetadata = null,
    /// Audio preprocessing options, for audio in `inlineData` or `fileData`.
    audioMetadata: ?AudioMetadata = null,
    /// How the model uses an input image; only valid on image parts.
    imageMetadata: ?ImageMetadata = null,
    /// Media resolution for the input media.
    mediaResolution: ?MediaResolution = null,
    /// Custom metadata associated with the Part.
    partMetadata: ?std.json.Value = null,
    /// Server-side tool call predicted by the model. The client echoes this
    /// back along with the corresponding `toolResponse` in a subsequent turn.
    toolCall: ?ToolCall = null,
    /// Output from a server-side `toolCall` execution.
    toolResponse: ?ToolResponse = null,
    /// The transcription of the audio part (output only).
    audioTranscription: ?Transcription = null,
    /// How the model processes this part's media for understanding.
    mediaProcessing: ?MediaProcessing = null,
    /// Speech-synthesis metadata (speaker, style); only valid on text parts.
    speechMetadata: ?SpeechMetadata = null,

    /// Fields that carry no data of their own: a part with a signature and
    /// only these set is a signature-only part.
    const non_data_fields = [_][]const u8{
        "thought",      "thoughtSignature",   "mediaResolution", "videoMetadata",
        "partMetadata", "audioTranscription", "mediaProcessing", "speechMetadata",
    };

    fn isSignatureOnly(self: Part) bool {
        if (self.thoughtSignature == null) return false;
        inline for (@typeInfo(Part).@"struct".field_names) |name| {
            const non_data = comptime for (non_data_fields) |f| {
                if (std.mem.eql(u8, f, name)) break true;
            } else false;
            if (!non_data and @field(self, name) != null) return false;
        }
        return true;
    }

    /// Like std's struct stringify, except a signature-only part is sent with
    /// `"text": ""`: the API may reject a part with no data field.
    pub fn jsonStringify(self: Part, jw: *std.json.Stringify) !void {
        var part = self;
        if (part.isSignatureOnly()) part.text = "";
        try jw.beginObject();
        const info = @typeInfo(Part).@"struct";
        inline for (info.field_names) |name| {
            const v = @field(part, name);
            if (v != null or jw.options.emit_null_optional_fields) {
                try jw.objectField(name);
                try jw.write(v);
            }
        }
        try jw.endObject();
    }
};

/// Extra metadata associated with a part for speech synthesis.
pub const SpeechMetadata = struct {
    /// Must match a `speaker` name in the multi-speaker voice config.
    speaker: ?[]const u8 = null,
    /// Style instruction for the voice (e.g. "excited, fast-paced").
    style: ?[]const u8 = null,
};

/// Contains the multi-part content of a message.
pub const Content = struct {
    /// The producer of the content. Must be either "user" or "model".
    role: ?[]const u8 = null,
    /// List of parts that constitute a single message.
    /// Gemini omits it on an empty model turn.
    parts: []const Part = &.{},
};

// --- Schema ---

/// A key-value pair for defining object properties in a `Schema`.
pub const Property = Properties.Entry;

/// Property name -> schema, serialized as a JSON object.
pub const Properties = jsonutil.StringMap(Schema);

/// Defines the format of input/output data. Represents a subset of an
/// OpenAPI 3.0 schema object.
/// See https://spec.openapis.org/oas/v3.0.3#schema-object
pub const Schema = struct {
    /// Data type of the schema field.
    type: ?SchemaType = null,
    /// Description of the data. The model uses this to understand the purpose of the schema.
    description: ?[]const u8 = null,
    /// Possible values of the field (for enum types).
    @"enum": ?[]const []const u8 = null,
    /// If type is ARRAY, specifies the schema of elements in the array.
    items: ?*const Schema = null,
    /// If type is OBJECT, maps property names to their schema definitions.
    properties: ?Properties = null,
    /// If type is OBJECT, lists property names that must be present.
    required: ?[]const []const u8 = null,
    /// Indicates if the value can be null.
    nullable: ?bool = null,
    /// Format of the data (e.g. "float", "int32", "email", "date-time").
    format: ?[]const u8 = null,
    /// Title for the schema.
    title: ?[]const u8 = null,
    /// Minimum allowed numeric value.
    minimum: ?f64 = null,
    /// Maximum allowed numeric value.
    maximum: ?f64 = null,
    /// Minimum number of items in an array.
    minItems: ?i64 = null,
    /// Maximum number of items in an array.
    maxItems: ?i64 = null,
    /// Minimum length of a string.
    minLength: ?i64 = null,
    /// Maximum length of a string.
    maxLength: ?i64 = null,
    /// Regex pattern that a string must match.
    pattern: ?[]const u8 = null,
};

// --- Safety ---

/// A safety setting that controls content blocking behavior for a specific harm category.
pub const SafetySetting = struct {
    /// The harm category to configure.
    category: ?HarmCategory = null,
    /// The threshold above which content is blocked.
    threshold: ?HarmBlockThreshold = null,
};

/// A safety rating for a piece of content, indicating harm probability and severity.
pub const SafetyRating = struct {
    /// The harm category of this rating.
    category: ?HarmCategory = null,
    /// The probability of harm for this category.
    probability: ?HarmProbability = null,
    /// The probability score of harm (0-1).
    probabilityScore: ?f32 = null,
    /// The severity level of harm.
    severity: ?HarmSeverity = null,
    /// The severity score (0-1).
    severityScore: ?f32 = null,
    /// Whether the content was blocked because of this rating.
    blocked: ?bool = null,
};

// --- Tools ---

/// Structured representation of a function declaration as defined by the OpenAPI 3.0 spec.
/// Can be used as a `Tool` by the model and executed by the client.
pub const FunctionDeclaration = struct {
    /// The name of the function. Must be a-z, A-Z, 0-9, underscores, dots, or dashes (max 64 chars).
    name: ?[]const u8 = null,
    /// Description and purpose of the function. The model uses this to decide how and whether to call it.
    description: ?[]const u8 = null,
    /// Parameters to this function in JSON Schema format.
    parameters: ?Schema = null,
};

/// Enables server-side code execution.
pub const ToolCodeExecution = struct {};

/// Enables Google Search grounding.
pub const GoogleSearch = struct {};

/// Tool details that the model may use to generate a response.
pub const Tool = struct {
    /// A list of function declarations available for the model to call.
    functionDeclarations: ?[]const FunctionDeclaration = null,
    /// Enables server-side code execution.
    codeExecution: ?ToolCodeExecution = null,
    /// Enables Google Search grounding.
    googleSearch: ?GoogleSearch = null,
};

/// Configuration for function calling behavior.
pub const FunctionCallingConfig = struct {
    /// Function calling mode (AUTO, ANY, NONE, VALIDATED).
    mode: ?FunctionCallingMode = null,
    /// Function names to call. Only used when mode is ANY.
    allowedFunctionNames: ?[]const []const u8 = null,
};

/// Tool config shared for all tools provided in the request.
pub const ToolConfig = struct {
    /// Function calling config.
    functionCallingConfig: ?FunctionCallingConfig = null,
    /// If true, the response includes the server-side tool calls and responses
    /// within `Content`, letting clients observe the server's tool invocations.
    includeServerSideToolInvocations: ?bool = null,
};

/// Configuration for prompt and response sanitization using the Model Armor service.
pub const ModelArmorConfig = struct {
    /// The resource name of the Model Armor template to use for prompt screening.
    promptTemplateName: ?[]const u8 = null,
    /// The resource name of the Model Armor template to use for response screening.
    responseTemplateName: ?[]const u8 = null,
};

/// Thinking level for the model's reasoning features.
pub const ThinkingLevel = enum {
    /// Thinking level is unspecified.
    THINKING_LEVEL_UNSPECIFIED,
    /// Minimal thinking level.
    MINIMAL,
    /// Low thinking level.
    LOW,
    /// Medium thinking level.
    MEDIUM,
    /// High thinking level.
    HIGH,
    /// Extra-high thinking level. Not every model takes it: gemini-3.8-flash
    /// answers it with HTTP 400.
    XHIGH,
};

// --- Thinking Config ---

/// Configuration for the model's thinking/reasoning features.
pub const ThinkingConfig = struct {
    /// Whether to include the model's thoughts in the response.
    includeThoughts: ?bool = null,
    /// Token budget for model thinking. Used by Gemini 2.5 models. Set to 0
    /// to disable thinking (where supported); -1 enables dynamic budgeting.
    thinkingBudget: ?i32 = null,
    /// Categorical effort level for model reasoning. Used by Gemini 3+
    /// models. Mutually exclusive with `thinkingBudget` on a given model.
    thinkingLevel: ?ThinkingLevel = null,
};

// --- Generation Config ---

/// Configuration for audio transcription (speech recognition).
pub const AudioTranscriptionConfig = struct {
    /// BCP-47 language codes providing hints about the languages present in
    /// the audio. If omitted or empty, defaults to automatic detection.
    languageCodes: ?[]const []const u8 = null,
    /// Custom vocabulary phrases that bias the ASR model to improve
    /// recognition of these specific terms.
    customVocabulary: ?[]const []const u8 = null,
    /// Configures speaker diarization.
    diarization: ?bool = null,
    /// Configures word-level timestamp generation.
    wordTimestamp: ?bool = null,
    /// Transcription mode; defaults to VERBATIM.
    mode: ?AudioTranscriptionMode = null,
};

/// Optional model configuration parameters for content generation.
pub const GenerationConfig = struct {
    /// Controls the degree of randomness in token selection (0.0-2.0).
    /// Lower values produce more deterministic output.
    temperature: ?f32 = null,
    /// Nucleus sampling threshold. Tokens are selected from most to least probable
    /// until their cumulative probability equals this value.
    topP: ?f32 = null,
    /// Top-k sampling: the model considers only the top k most probable tokens.
    topK: ?f32 = null,
    /// Number of response candidates to generate.
    candidateCount: ?i32 = null,
    /// Maximum number of tokens in the generated response.
    maxOutputTokens: ?i32 = null,
    /// Sequences that will stop generation when encountered.
    stopSequences: ?[]const []const u8 = null,
    /// Penalizes tokens that have already appeared, encouraging diversity.
    presencePenalty: ?f32 = null,
    /// Penalizes tokens based on frequency of appearance, reducing repetition.
    frequencyPenalty: ?f32 = null,
    /// Random seed for deterministic generation.
    seed: ?i32 = null,
    /// Output format MIME type (e.g. "text/plain", "application/json").
    responseMimeType: ?[]const u8 = null,
    /// Schema defining the expected structure of JSON output.
    responseSchema: ?Schema = null,
    /// Whether to return log probabilities of generated tokens.
    responseLogprobs: ?bool = null,
    /// Number of top candidate tokens to return log probabilities for.
    logprobs: ?i32 = null,
    /// Configuration for the model's thinking/reasoning features.
    thinkingConfig: ?ThinkingConfig = null,
    /// Resource name of cached content to use as context.
    cachedContent: ?[]const u8 = null,
    /// Requested response modalities.
    responseModalities: ?[]const Modality = null,
    /// Media resolution for input media.
    mediaResolution: ?MediaResolution = null,
    /// Whether to include audio timestamps in the response.
    audioTimestamp: ?bool = null,
    /// Output schema of the generated response (alternative to responseSchema).
    responseJsonSchema: ?std.json.Value = null,
    /// Configuration for audio transcription (speech recognition).
    audioTranscriptionConfig: ?AudioTranscriptionConfig = null,
};

// --- Request ---

/// Request body for the generateContent endpoint.
pub const GenerateContentRequest = struct {
    /// The content of the conversation so far.
    contents: []const Content,
    /// Optional generation parameters.
    generationConfig: ?GenerationConfig = null,
    /// System instructions to steer the model toward better performance.
    systemInstruction: ?Content = null,
    /// Safety settings to filter content.
    safetySettings: ?[]const SafetySetting = null,
    /// Tools the model may use to generate a response.
    tools: ?[]const Tool = null,
    /// Configuration for tool usage.
    toolConfig: ?ToolConfig = null,
    /// Settings for prompt and response sanitization using the Model Armor service.
    modelArmorConfig: ?ModelArmorConfig = null,
    /// The service tier to use for the request.
    serviceTier: ?ServiceTier = null,
    /// User-defined metadata labels for the request.
    labels: ?std.json.Value = null,
    /// Resumes generation from a candidate that stopped with `CONTINUATION`
    /// (base64, as returned).
    continuationToken: ?[]const u8 = null,
    /// Request-level prefix caching controls; omitted, the project default
    /// applies. Cannot be combined with `generationConfig.cachedContent` unless
    /// `mode` is `OFF`. Developer API only: Vertex AI rejects it.
    cacheControl: ?RequestCacheControl = null,
};

// --- Response Types ---

/// A citation to an external source.
pub const CitationSource = struct {
    /// Start index of the cited text in the response.
    startIndex: ?i32 = null,
    /// End index of the cited text in the response.
    endIndex: ?i32 = null,
    /// URI of the cited source.
    uri: ?[]const u8 = null,
    /// License of the cited source.
    license: ?[]const u8 = null,
};

/// Source attribution metadata for generated content.
pub const CitationMetadata = struct {
    citationSources: ?[]const CitationSource = null,
};

/// Top candidate tokens with log probabilities at a generation step.
pub const TopCandidates = struct {
    /// Sorted by log probability in descending order.
    candidates: ?[]const TokenLogprob = null,
};

/// Log probability information for a token.
pub const TokenLogprob = struct {
    /// The candidate token string value.
    token: ?[]const u8 = null,
    /// The token ID.
    tokenId: ?i32 = null,
    /// The log probability of the token.
    logProbability: ?f64 = null,
};

/// Log probability results for a candidate.
pub const LogprobsResult = struct {
    /// Length = total number of decoding steps. The chosen candidates may or may not
    /// be in topCandidates.
    topCandidates: ?[]const TopCandidates = null,
    /// Length = total number of decoding steps.
    chosenCandidates: ?[]const TokenLogprob = null,
};

/// A grounding chunk from a web source.
pub const GroundingChunkWeb = struct {
    /// URI reference of the grounding chunk.
    uri: ?[]const u8 = null,
    /// Title of the grounding chunk.
    title: ?[]const u8 = null,
};

/// A grounding chunk from a retrieved context.
pub const GroundingChunkRetrievedContext = struct {
    /// URI reference of the attribution.
    uri: ?[]const u8 = null,
    /// Title of the attribution.
    title: ?[]const u8 = null,
    /// Text of the attribution.
    text: ?[]const u8 = null,
    /// Page number of the retrieved context. Not supported on Vertex AI.
    pageNumber: ?i32 = null,
    /// Media ID. Not supported on Vertex AI.
    mediaId: ?[]const u8 = null,
};

/// Grounding chunk — a reference to a source used to ground the response.
pub const GroundingChunk = struct {
    /// Grounding chunk from the web.
    web: ?GroundingChunkWeb = null,
    /// Grounding chunk from a retrieved context.
    retrievedContext: ?GroundingChunkRetrievedContext = null,
};

/// Segment of the content grounded by a supporting reference.
pub const GroundingSupport = struct {
    /// Indices into the grounding chunks.
    groundingChunkIndices: ?[]const i32 = null,
    /// Confidence scores of the support references (0-1).
    confidenceScores: ?[]const f64 = null,
    /// Content of the grounding support segment.
    segment: ?Segment = null,
    /// Indices into the `renderedParts` field of the `GroundingMetadata`,
    /// specifying which rendered parts are associated with this support.
    renderedParts: ?[]const i32 = null,
};

/// A segment of content.
pub const Segment = struct {
    /// Start index in the response.
    startIndex: ?i32 = null,
    /// End index in the response.
    endIndex: ?i32 = null,
    /// The text corresponding to the segment.
    text: ?[]const u8 = null,
    /// Part index in the response.
    partIndex: ?i32 = null,
};

/// Search entry point returned with grounding metadata.
pub const SearchEntryPoint = struct {
    /// The rendered search entry point HTML snippet.
    renderedContent: ?[]const u8 = null,
    /// Base64 encoded JSON of the search entry point.
    sdkBlob: ?[]const u8 = null,
};

/// Metadata about grounding sources used in the response.
pub const GroundingMetadata = struct {
    /// List of grounding chunks (supporting references).
    groundingChunks: ?[]const GroundingChunk = null,
    /// List of grounding supports.
    groundingSupports: ?[]const GroundingSupport = null,
    /// Google search entry point.
    searchEntryPoint: ?SearchEntryPoint = null,
    /// Web search queries for follow-up.
    webSearchQueries: ?[]const []const u8 = null,
};

/// Video metadata for a video Part.
pub const VideoMetadata = struct {
    /// The start offset of the video.
    startOffset: ?[]const u8 = null,
    /// The end offset of the video.
    endOffset: ?[]const u8 = null,
    /// Frame rate of the video sent to the model, in (0.0, 24.0]. Defaults to 1.0.
    fps: ?f64 = null,
    /// Content layers to return: "FRAMES", "AUDIO", "TRANSCRIPT". Defaults
    /// to frames and audio.
    contentLayers: ?[]const []const u8 = null,
};

/// Static preprocessing options for a document Part.
pub const DocumentMetadata = struct {
    /// 1-indexed inclusive start page.
    startPage: ?i32 = null,
    /// 1-indexed inclusive end page.
    endPage: ?i32 = null,
    /// Content layers to return: "PAGE_IMAGE", "PAGE_TEXT". Defaults to
    /// page images.
    contentLayers: ?[]const []const u8 = null,
};

/// Static preprocessing options for a spreadsheet Part.
pub const SpreadsheetMetadata = struct {
    /// The range of cells to extract, in A1 notation (e.g. "A1:D10").
    /// Defaults to the full occupied area of the sheet.
    visibleCells: ?[]const u8 = null,
    /// 1-indexed index of the sheet to extract, in workbook order. Defaults
    /// to the first sheet.
    sheetIndex: ?i32 = null,
    /// Content layers to return: "DATA", "FORMULAS", "VISUAL". Defaults to
    /// data and formulas.
    contentLayers: ?[]const []const u8 = null,
};

/// Static preprocessing options for an audio Part.
pub const AudioMetadata = struct {
    /// The start offset of the audio (e.g. "10s").
    startOffset: ?[]const u8 = null,
    /// The end offset of the audio.
    endOffset: ?[]const u8 = null,
};

/// How the model uses an input image in a masked edit.
pub const ImageReferenceType = union(enum) {
    REFERENCE_TYPE_UNSPECIFIED,
    /// The image to edit; the mask is applied to it. At most one per turn.
    BASE_IMAGE,
    /// A mask over the base image: white pixels mark the area to edit. Must
    /// match the base image's size.
    MASK,
    unknown: []const u8,

    pub const jsonParse = jsonutil.StringUnionMethods(@This()).jsonParse;
    pub const jsonStringify = jsonutil.StringUnionMethods(@This()).jsonStringify;
};

/// Metadata describing how the model uses an input image Part.
pub const ImageMetadata = struct {
    /// How the model uses this image.
    referenceType: ?ImageReferenceType = null,
};

/// A response candidate generated from the model.
pub const Candidate = struct {
    /// The generated content.
    content: ?Content = null,
    /// The reason why the model stopped generating tokens.
    finishReason: ?FinishReason = null,
    /// Human-readable message describing why generation stopped.
    finishMessage: ?[]const u8 = null,
    /// Safety ratings for this candidate.
    safetyRatings: ?[]const SafetyRating = null,
    /// Source attribution of the generated content.
    citationMetadata: ?CitationMetadata = null,
    /// Number of tokens for this candidate.
    tokenCount: ?i32 = null,
    /// Average log probability of tokens. Higher values suggest more confident responses.
    avgLogprobs: ?f64 = null,
    /// The index of this candidate.
    index: ?i32 = null,
    /// Detailed log probability information for the tokens in this candidate.
    logprobsResult: ?LogprobsResult = null,
    /// Grounding metadata (sources used when Google Search grounding is enabled).
    groundingMetadata: ?GroundingMetadata = null,
    /// Opaque token (base64) returned with finishReason `CONTINUATION`; pass it
    /// as the next request's `continuationToken` to keep generating.
    continuationToken: ?[]const u8 = null,
};

/// Response modality type.
pub const Modality = enum {
    MODALITY_UNSPECIFIED,
    TEXT,
    IMAGE,
    AUDIO,
};

/// Media modality type (superset of Modality, used in token count breakdowns).
/// Known values are void tags; any value the API adds later is preserved in
/// `unknown` rather than failing the parse.
pub const MediaModality = union(enum) {
    MODALITY_UNSPECIFIED,
    TEXT,
    IMAGE,
    VIDEO,
    AUDIO,
    DOCUMENT,
    unknown: []const u8,

    pub const jsonParse = jsonutil.StringUnionMethods(@This()).jsonParse;
    pub const jsonStringify = jsonutil.StringUnionMethods(@This()).jsonStringify;
};

/// Token count broken down by modality.
pub const ModalityTokenCount = struct {
    /// The modality.
    modality: ?MediaModality = null,
    /// The number of tokens for this modality.
    tokenCount: ?i32 = null,
};

/// Token usage metadata for a generate content request/response.
pub const UsageMetadata = struct {
    /// Number of tokens in the prompt.
    promptTokenCount: ?i32 = null,
    /// Total number of tokens in the generated candidates.
    candidatesTokenCount: ?i32 = null,
    /// Total token count (prompt + candidates).
    totalTokenCount: ?i32 = null,
    /// Number of tokens from cached content.
    cachedContentTokenCount: ?i32 = null,
    /// Number of tokens in the model's thinking/reasoning output.
    thoughtsTokenCount: ?i32 = null,
    /// Number of tokens in tool execution results included in the prompt.
    toolUsePromptTokenCount: ?i32 = null,
    /// Per-modality breakdown of cached content tokens.
    cacheTokensDetails: ?[]const ModalityTokenCount = null,
    /// Per-modality breakdown of candidate tokens.
    candidatesTokensDetails: ?[]const ModalityTokenCount = null,
    /// Per-modality breakdown of prompt tokens.
    promptTokensDetails: ?[]const ModalityTokenCount = null,
    /// Per-modality breakdown of tool use prompt tokens.
    toolUsePromptTokensDetails: ?[]const ModalityTokenCount = null,
    /// The service tier that served the request.
    serviceTier: ?ServiceTier = null,
};

/// Content filter results for a prompt. Only present when no candidates were
/// generated due to content violations.
pub const PromptFeedback = struct {
    /// The reason the prompt was blocked.
    blockReason: ?[]const u8 = null,
    /// Safety ratings for the prompt.
    safetyRatings: ?[]const SafetyRating = null,
};

/// Response from the generateContent or streamGenerateContent endpoint.
pub const GenerateContentResponse = struct {
    /// Response candidates generated by the model.
    candidates: ?[]const Candidate = null,
    /// Token usage metadata.
    usageMetadata: ?UsageMetadata = null,
    /// The model version used to generate the response.
    modelVersion: ?[]const u8 = null,
    /// Unique response identifier.
    responseId: ?[]const u8 = null,
    /// Timestamp when the request was made.
    createTime: ?[]const u8 = null,
    /// Current status of the model.
    modelStatus: ?ModelStatus = null,
    /// Content filter results for the prompt (only when candidates were blocked).
    promptFeedback: ?PromptFeedback = null,

    /// Extract text from the first candidate's first part.
    pub fn text(self: GenerateContentResponse) ?[]const u8 {
        const candidates = self.candidates orelse return null;
        if (candidates.len == 0) return null;
        const content = candidates[0].content orelse return null;
        // Thinking models (e.g. Gemini 3 flash) may emit reasoning summaries
        // in parts marked `thought: true`. Those are internal chain-of-thought,
        // not the final answer — skip them and return the first non-thought
        // text part. Without this filter, parts[0] (often the thought) leaks
        // into the caller as the "response".
        for (content.parts) |part| {
            if (part.thought == true) continue;
            if (part.text) |t| return t;
        }
        return null;
    }

    /// Extract the first function call from the first candidate.
    pub fn firstFunctionCall(self: GenerateContentResponse) ?FunctionCall {
        const candidates = self.candidates orelse return null;
        if (candidates.len == 0) return null;
        const content = candidates[0].content orelse return null;
        for (content.parts) |part| {
            if (part.functionCall) |fc| return fc;
        }
        return null;
    }

    /// Return all parts from the first candidate.
    pub fn parts(self: GenerateContentResponse) ?[]const Part {
        const candidates = self.candidates orelse return null;
        if (candidates.len == 0) return null;
        const content = candidates[0].content orelse return null;
        if (content.parts.len == 0) return null;
        return content.parts;
    }
};

// --- Model Info ---

/// A trained machine learning model.
pub const Model = struct {
    /// Resource name of the model (e.g. "models/gemini-2.5-flash").
    name: ?[]const u8 = null,
    /// Human-readable display name.
    displayName: ?[]const u8 = null,
    /// Description of the model.
    description: ?[]const u8 = null,
    /// Version ID of the model.
    version: ?[]const u8 = null,
    /// Maximum number of input tokens the model can handle.
    inputTokenLimit: ?i32 = null,
    /// Maximum number of output tokens the model can generate.
    outputTokenLimit: ?i32 = null,
    /// List of generation methods the model supports.
    supportedGenerationMethods: ?[]const []const u8 = null,
    /// Default temperature for sampling.
    temperature: ?f32 = null,
    /// Maximum allowed temperature value.
    maxTemperature: ?f32 = null,
    /// Default top-p sampling threshold.
    topP: ?f32 = null,
    /// Default top-k sampling value.
    topK: ?i32 = null,
};

/// Response from the listModels endpoint.
pub const ListModelsResponse = struct {
    models: ?[]const Model = null,
    /// Vertex AI `publishers/google/models` responses use this key instead
    /// of `models`; entries carry no `supportedGenerationMethods`.
    publisherModels: ?[]const Model = null,
    /// Token for fetching the next page of results.
    nextPageToken: ?[]const u8 = null,
};

// --- Token Counting ---

/// Request body for the countTokens endpoint.
pub const CountTokensRequest = struct {
    contents: []const Content,
    systemInstruction: ?Content = null,
    tools: ?[]const Tool = null,
    generationConfig: ?GenerationConfig = null,
};

/// Response from the countTokens endpoint.
pub const CountTokensResponse = struct {
    /// Total number of tokens.
    totalTokens: ?i32 = null,
    /// Number of tokens in the cached part of the prompt.
    cachedContentTokenCount: ?i32 = null,
};

// --- Embeddings ---

/// Request body for the embedContent endpoint.
pub const EmbedContentRequest = struct {
    /// The content to generate an embedding for.
    content: ?Content = null,
    /// Type of task for which the embedding will be used.
    taskType: ?[]const u8 = null,
    /// Title for the text. Only applicable when taskType is "RETRIEVAL_DOCUMENT".
    title: ?[]const u8 = null,
    /// Reduced dimension for the output embedding.
    outputDimensionality: ?i32 = null,
};

/// The embedding generated from an input content.
pub const ContentEmbedding = struct {
    /// A list of floats representing the embedding vector.
    values: ?[]const f32 = null,
};

/// Response from the embedContent endpoint.
pub const EmbedContentResponse = struct {
    embedding: ?ContentEmbedding = null,
};

// --- Tests ---

test "GenerateContentRequest serializes to JSON" {
    const parts_arr = [_]Part{.{ .text = "hello" }};
    const contents = [_]Content{.{ .role = "user", .parts = &parts_arr }};
    const req = GenerateContentRequest{
        .contents = &contents,
        .generationConfig = .{ .temperature = 0.5 },
    };
    var buf: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer buf.deinit();
    try std.json.Stringify.value(req, .{ .emit_null_optional_fields = false }, &buf.writer);
    const json = buf.written();
    try std.testing.expect(std.mem.find(u8, json, "hello") != null);
    try std.testing.expect(std.mem.find(u8, json, "temperature") != null);
}

test "GenerateContentRequest with systemInstruction serializes correctly" {
    const parts_arr = [_]Part{.{ .text = "hello" }};
    const contents = [_]Content{.{ .role = "user", .parts = &parts_arr }};
    const sys_parts = [_]Part{.{ .text = "You are helpful." }};
    const req = GenerateContentRequest{
        .contents = &contents,
        .systemInstruction = .{ .parts = &sys_parts },
        .generationConfig = .{ .temperature = 0, .maxOutputTokens = 100 },
    };
    var buf: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer buf.deinit();
    try std.json.Stringify.value(req, .{ .emit_null_optional_fields = false }, &buf.writer);
    const json = buf.written();
    try std.testing.expect(std.mem.find(u8, json, "systemInstruction") != null);
    try std.testing.expect(std.mem.find(u8, json, "You are helpful.") != null);
    try std.testing.expect(std.mem.find(u8, json, "maxOutputTokens") != null);
}

test "SafetySetting serializes with enum tag names" {
    const setting = SafetySetting{
        .category = .HARM_CATEGORY_HARASSMENT,
        .threshold = .BLOCK_MEDIUM_AND_ABOVE,
    };
    var buf: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer buf.deinit();
    try std.json.Stringify.value(setting, .{ .emit_null_optional_fields = false }, &buf.writer);
    const json = buf.written();
    try std.testing.expect(std.mem.find(u8, json, "HARM_CATEGORY_HARASSMENT") != null);
    try std.testing.expect(std.mem.find(u8, json, "BLOCK_MEDIUM_AND_ABOVE") != null);
}

test "GenerateContentResponse.text extracts text" {
    const json =
        \\{"candidates":[{"content":{"role":"model","parts":[{"text":"I am Gemini"}]},"finishReason":"STOP"}]}
    ;
    const parsed = try std.json.parseFromSlice(
        GenerateContentResponse,
        std.testing.allocator,
        json,
        .{ .ignore_unknown_fields = true },
    );
    defer parsed.deinit();
    try std.testing.expectEqualStrings("I am Gemini", parsed.value.text().?);
}

test "GenerateContentResponse parses safety ratings" {
    const json =
        \\{"candidates":[{"content":{"parts":[{"text":"hi"}]},"finishReason":"STOP","safetyRatings":[{"category":"HARM_CATEGORY_HARASSMENT","probability":"NEGLIGIBLE"}]}]}
    ;
    const parsed = try std.json.parseFromSlice(
        GenerateContentResponse,
        std.testing.allocator,
        json,
        .{ .ignore_unknown_fields = true },
    );
    defer parsed.deinit();
    const ratings = parsed.value.candidates.?[0].safetyRatings.?;
    try std.testing.expect(std.meta.activeTag(ratings[0].category.?) == .HARM_CATEGORY_HARASSMENT);
    try std.testing.expect(std.meta.activeTag(ratings[0].probability.?) == .NEGLIGIBLE);
}

test "GenerateContentResponse parses function call" {
    const json =
        \\{"candidates":[{"content":{"role":"model","parts":[{"functionCall":{"name":"get_weather","args":{"city":"London"}}}]},"finishReason":"STOP"}]}
    ;
    const parsed = try std.json.parseFromSlice(
        GenerateContentResponse,
        std.testing.allocator,
        json,
        .{ .ignore_unknown_fields = true },
    );
    defer parsed.deinit();
    const fc = parsed.value.candidates.?[0].content.?.parts[0].functionCall.?;
    try std.testing.expectEqualStrings("get_weather", fc.name.?);
}

test "GenerateContentResponse parses server-side tool call" {
    const json =
        \\{"candidates":[{"content":{"role":"model","parts":[{"toolCall":{"id":"t1","toolType":"GOOGLE_SEARCH_WEB","toolName":"google_search","args":{"query":"zig"}}}]},"finishReason":"STOP"}]}
    ;
    const parsed = try std.json.parseFromSlice(
        GenerateContentResponse,
        std.testing.allocator,
        json,
        .{ .ignore_unknown_fields = true },
    );
    defer parsed.deinit();
    const tc = parsed.value.candidates.?[0].content.?.parts[0].toolCall.?;
    try std.testing.expectEqualStrings("google_search", tc.toolName.?);
    try std.testing.expect(tc.toolType.? == .GOOGLE_SEARCH_WEB);
}

test "GenerateContentResponse parses content without parts" {
    const json =
        \\{"candidates":[{"content":{"role":"model"},"finishReason":"STOP"}]}
    ;
    const parsed = try std.json.parseFromSlice(
        GenerateContentResponse,
        std.testing.allocator,
        json,
        .{ .ignore_unknown_fields = true },
    );
    defer parsed.deinit();
    try std.testing.expectEqual(0, parsed.value.candidates.?[0].content.?.parts.len);
    try std.testing.expect(parsed.value.text() == null);
}

test "FinishReason parses from JSON" {
    const json =
        \\{"candidates":[{"content":{"parts":[{"text":"done"}]},"finishReason":"MAX_TOKENS"}]}
    ;
    const parsed = try std.json.parseFromSlice(
        GenerateContentResponse,
        std.testing.allocator,
        json,
        .{ .ignore_unknown_fields = true },
    );
    defer parsed.deinit();
    try std.testing.expect(std.meta.activeTag(parsed.value.candidates.?[0].finishReason.?) == .MAX_TOKENS);
}

test "FinishReason preserves unknown values" {
    const json_str =
        \\{"candidates":[{"content":{"parts":[{"text":"x"}]},"finishReason":"SOME_FUTURE_REASON"}]}
    ;
    const parsed = try std.json.parseFromSlice(
        GenerateContentResponse,
        std.testing.allocator,
        json_str,
        .{ .ignore_unknown_fields = true },
    );
    defer parsed.deinit();
    try std.testing.expectEqualStrings("SOME_FUTURE_REASON", parsed.value.candidates.?[0].finishReason.?.unknown);
}

test "Schema serializes with enum type" {
    const schema = Schema{
        .type = .OBJECT,
        .description = "A person",
        .required = &.{"name"},
    };
    var buf: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer buf.deinit();
    try std.json.Stringify.value(schema, .{ .emit_null_optional_fields = false }, &buf.writer);
    const json = buf.written();
    try std.testing.expect(std.mem.find(u8, json, "OBJECT") != null);
    try std.testing.expect(std.mem.find(u8, json, "A person") != null);
}

test "ThinkingConfig serializes correctly with thinkingLevel" {
    const config = ThinkingConfig{
        .thinkingLevel = .HIGH,
    };
    var buf: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer buf.deinit();
    try std.json.Stringify.value(config, .{ .emit_null_optional_fields = false }, &buf.writer);
    const json = buf.written();
    try std.testing.expect(std.mem.find(u8, json, "thinkingLevel") != null);
    try std.testing.expect(std.mem.find(u8, json, "HIGH") != null);
}

test "Candidate parses CONTINUATION and continuationToken" {
    const json =
        \\{"candidates":[{"content":{"role":"model","parts":[{"text":"partial"}]},"finishReason":"CONTINUATION","continuationToken":"YWJj"}]}
    ;
    const parsed = try std.json.parseFromSlice(
        GenerateContentResponse,
        std.testing.allocator,
        json,
        .{ .ignore_unknown_fields = true },
    );
    defer parsed.deinit();
    const c = parsed.value.candidates.?[0];
    try std.testing.expect(std.meta.activeTag(c.finishReason.?) == .CONTINUATION);
    try std.testing.expectEqualStrings("YWJj", c.continuationToken.?);
}

test "Part sends empty text on a signature-only part" {
    const cases = [_]struct { part: Part, want: []const u8 }{
        .{ .part = .{ .thoughtSignature = "c2ln" }, .want =
        \\{"text":"","thoughtSignature":"c2ln"}
        },
        .{ .part = .{ .thought = true, .thoughtSignature = "c2ln" }, .want =
        \\{"text":"","thought":true,"thoughtSignature":"c2ln"}
        },
        .{ .part = .{ .text = "hi", .thoughtSignature = "c2ln" }, .want =
        \\{"text":"hi","thoughtSignature":"c2ln"}
        },
        .{ .part = .{ .functionCall = .{ .name = "f" }, .thoughtSignature = "c2ln" }, .want =
        \\{"functionCall":{"name":"f"},"thoughtSignature":"c2ln"}
        },
        .{ .part = .{ .inlineData = .{ .data = "AA==", .mimeType = "image/png" }, .thoughtSignature = "c2ln" }, .want =
        \\{"inlineData":{"data":"AA==","mimeType":"image/png"},"thoughtSignature":"c2ln"}
        },
        .{ .part = .{ .thought = true }, .want =
        \\{"thought":true}
        },
    };
    for (cases) |c| {
        var buf: std.Io.Writer.Allocating = .init(std.testing.allocator);
        defer buf.deinit();
        try std.json.Stringify.value(c.part, .{ .emit_null_optional_fields = false }, &buf.writer);
        try std.testing.expectEqualStrings(c.want, buf.written());
    }
}

test "UsageMetadata parses serviceTier, keeping unknown tiers" {
    const json =
        \\{"usageMetadata":{"totalTokenCount":3,"serviceTier":"flex"}}
    ;
    const parsed = try std.json.parseFromSlice(GenerateContentResponse, std.testing.allocator, json, .{ .ignore_unknown_fields = true });
    defer parsed.deinit();
    try std.testing.expect(parsed.value.usageMetadata.?.serviceTier.? == .flex);

    const future = try std.json.parseFromSlice(UsageMetadata, std.testing.allocator,
        \\{"serviceTier":"batch"}
    , .{ .ignore_unknown_fields = true });
    defer future.deinit();
    try std.testing.expectEqualStrings("batch", future.value.serviceTier.?.unknown);
}

test "Part serializes imageMetadata" {
    const part: Part = .{
        .inlineData = .{ .data = "AA==", .mimeType = "image/png" },
        .imageMetadata = .{ .referenceType = .MASK },
    };
    var buf: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer buf.deinit();
    try std.json.Stringify.value(part, .{ .emit_null_optional_fields = false }, &buf.writer);
    try std.testing.expectEqualStrings(
        \\{"inlineData":{"data":"AA==","mimeType":"image/png"},"imageMetadata":{"referenceType":"MASK"}}
    , buf.written());
}
