#version 450
layout(set = 0, binding = 0) uniform sampler2D images[2];
layout(location = 0) in vec2 uv;
layout(location = 1) flat in int index;
layout(location = 0) out vec4 color;
void main() { color = texture(images[index], uv); }
