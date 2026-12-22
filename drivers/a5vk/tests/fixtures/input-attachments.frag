#version 450
layout(input_attachment_index = 0, set = 0, binding = 0) uniform subpassInput color_input;
layout(input_attachment_index = 1, set = 0, binding = 1) uniform usubpassInput uint_input;
layout(input_attachment_index = 2, set = 0, binding = 2) uniform subpassInputMS ms_input;
layout(location = 0) out vec4 result;
void main() {
    result = subpassLoad(color_input) + vec4(subpassLoad(uint_input)) + subpassLoad(ms_input, 1);
}
