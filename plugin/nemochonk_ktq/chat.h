// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 hazyumps
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Derived from StillDeadcode/radiance#1394 (mistrallarge5), adapted for nemochonk_ktq.
/* NemoChonk-Nano (Mistral Tekken v15) reply format: [THINK]...[/THINK] and
 * [TOOL_CALLS]NAME[ARGS]{json}.
 *
 * Reply grammar:
 *   reply     := [ "[THINK]" reasoning "[/THINK]" ] content? tool_call* "</s>"
 *   tool_call := "[TOOL_CALLS]" NAME "[ARGS]" json_object
 *
 * Rules:
 *   - The model emits [THINK] directly because the chat template writes no generation prompt.
 *   - [TOOL_CALLS] inside an unclosed thinking block ends reasoning.
 *   - Parallel calls appear back to back, each opened by [TOOL_CALLS] and closed by the JSON
 *     object's closing brace.
 *   - Arguments use one JSON object (RAD_CHAT_ARGS_OBJECT).
 *   - Tekken v15 omits [CALL_ID]; the server assigns call IDs.
 *
 * Naming [THINK], [/THINK], [TOOL_CALLS], and [ARGS] makes the decoder render those special
 * tokens as text for the chat parser. */
#pragma once
#include "rad_builder.h"

namespace mistrallarge5 {

inline const RadChatFormat* mistrallarge5_chat_format() {
    static const char* const triggers[] = { "[TOOL_CALLS]" };
    static const RadChatFormat f = [] {
        RadChatFormat x{};
        x.struct_size = sizeof(x);
        x.name = "plugin:mistrallarge5";
        x.reasoning_open = "[THINK]";
        x.reasoning_close = "[/THINK]";
        x.reasoning_breaks = triggers;
        x.n_reasoning_breaks = 1;
        x.reasoning_in_prompt = RAD_CHAT_THINK_NEVER;
        x.name_prefix = "[TOOL_CALLS]";
        x.name_suffix = "[ARGS]";
        x.call_end = "";
        x.string_value = RAD_CHAT_VALUE_RAW;
        x.other_value = RAD_CHAT_VALUE_JSON;
        x.value_newlines = 0;
        x.triggers = triggers;
        x.n_triggers = 1;
        x.args_form = RAD_CHAT_ARGS_OBJECT;
        return x;
    }();
    return &f;
}

/* Return the shared Tekken v15 chat format for this model family. */
inline const RadChatFormat* chat_format(const RadModelMeta*) { return mistrallarge5_chat_format(); }

}  /* namespace mistrallarge5 */
