#version 450
#extension GL_EXT_multiview : require
layout(input_attachment_index = 0, set = 0, binding = 0) uniform subpassInput color_input;
layout(location = 0) out vec4 result;
void main() {
    result = subpassLoad(color_input) * float(gl_ViewIndex);
}
