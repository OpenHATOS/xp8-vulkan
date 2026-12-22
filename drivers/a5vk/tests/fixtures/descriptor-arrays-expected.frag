#version 450
// descriptor-arrays.frag, with one binding for each descriptor that it uses.
layout(set = 0, binding = 0) uniform sampler2D combined_5;
layout(set = 0, binding = 1) uniform sampler2D combined_1;
layout(set = 0, binding = 2) uniform texture2D image_0;
layout(set = 0, binding = 3) uniform texture2D image_1;
layout(set = 0, binding = 4) uniform sampler sampler_0;
layout(set = 0, binding = 5) uniform sampler sampler_1;
layout(set = 0, binding = 6) uniform Block { vec4 value; } block_1;
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 color;
void main() {
    color = texture(combined_5, uv) + texture(combined_1, uv)
        + texture(sampler2D(image_1, sampler_0), uv)
        + texture(sampler2D(image_0, sampler_1), uv)
        + block_1.value;
}
