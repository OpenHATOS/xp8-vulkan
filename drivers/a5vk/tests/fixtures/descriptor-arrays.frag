#version 450
layout(set = 0, binding = 0) uniform sampler2D combined[6];
layout(set = 0, binding = 1) uniform texture2D images[2];
layout(set = 0, binding = 2) uniform sampler samplers[2];
layout(set = 0, binding = 3) uniform Block { vec4 value; } blocks[2];
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 color;
void main() {
    color = texture(combined[5], uv) + texture(combined[1], uv)
        + texture(sampler2D(images[1], samplers[0]), uv)
        + texture(sampler2D(images[0], samplers[1]), uv)
        + blocks[1].value;
}
