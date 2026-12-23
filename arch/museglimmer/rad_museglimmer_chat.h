/* Muse Glimmer's reply format: the multi-channel ATEM protocol its chat template renders.
 *
 * The template's generation prompt ends at `<|start|>assistant`, so the model opens its own
 * channels, separated by `<|eom|><|start|>assistant`:
 *
 *   to=self<|message|> ...reasoning... <|eom|><|start|>assistant to=user<|message|> ...answer...
 *   to=commentary<|message|> ...user-visible update... <|eom|><|start|>assistant
 *   to=NAME<|message|>\n<atem:function_calls>\n<atem:invoke name="NAME">\n
 *     <atem:parameter name="k">value</atem:parameter>\n</atem:invoke>\n</atem:function_calls>
 *
 * `args_form = RAD_CHAT_ARGS_MUSE` enables strict channel-state tracking in the streaming parser:
 *   1. `<atem:function_calls>` / `<atem:invoke>` / `<atem:parameter>` quoted inside `to=self`
 *      reasoning stay strictly inside `reasoning_content` and never break out or emit calls.
 *   2. Channel framing headers (`to=self<|message|>`, `to=user<|message|>`,
 *      `to=commentary<|message|>`, `to=<tool><|message|>`, `<|eom|><|start|>assistant ...`)
 *      are consumed as protocol framing and never leak into `message.content`.
 *   3. Single-tool and multi-tool ATEM blocks inside `to=<tool>` channels parse cleanly in both
 *      one-shot and streaming modes with string parameters raw and non-string parameters JSON.
 */
#pragma once
#include "rad_builder.h"

namespace museglimmer {

inline RadChatFormat make_muse_chat_format(const char* plugin_name) {
    RadChatFormat x{};
    x.struct_size = (uint32_t)sizeof(x);
    x.name = plugin_name;
    x.reasoning_open = "to=self<|message|>";
    x.reasoning_close = "<|eom|><|start|>assistant to=user<|message|>";
    /* Strict channel mode (`RAD_CHAT_ARGS_MUSE`): reasoning ends ONLY on channel framing
     * (`<|eom|>` / `<|start|>assistant`), never on quoted `<atem:function_calls>` text. */
    x.reasoning_breaks = nullptr;
    x.n_reasoning_breaks = 0;
    /* The model opens its own channel; the prompt carries none. */
    x.reasoning_in_prompt = RAD_CHAT_THINK_NEVER;
    x.content_open = "to=user<|message|>";
    x.section_open = "<atem:function_calls>";
    x.section_close = "</atem:function_calls>";
    x.call_open = "<atem:invoke ";
    x.name_prefix = "name=\"";
    x.name_suffix = "\">";
    x.call_end = "</atem:invoke>";
    x.arg_prefix = "<atem:parameter name=\"";
    x.arg_name_suffix = "\">";
    x.arg_value_suffix = "</atem:parameter>";
    x.string_value = RAD_CHAT_VALUE_RAW;   /* the template writes string arguments raw */
    x.other_value = RAD_CHAT_VALUE_JSON;   /* booleans, numbers, arrays, objects as tojson */
    x.value_newlines = 1;
    x.args_form = RAD_CHAT_ARGS_MUSE;
    /* No grammar triggers: the reference deployment (vLLM's --tool-call-parser muse) runs
     * unconstrained and parses whatever the model writes. A trigger arms the lazy tool-call
     * grammar, and with the DFlash drafter the trigger fires mid-verify -- inside drafted
     * text -- at the reasoning-to-call boundary, which spins the sampler and loops the
     * channel header. The streaming parser reads natural multi-channel ATEM as it is. */
    return x;
}

inline const RadChatFormat* muse_chat_format() {
    static const RadChatFormat f = make_muse_chat_format("plugin:museglimmer");
    return &f;
}

}  /* namespace museglimmer */