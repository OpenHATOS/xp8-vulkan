#version 450
// GPU clear, float colour targets: the clear value arrives as a push constant,
// so one pipeline serves every clear value (drivers/a5vk/src/clear.rs).
layout(push_constant) uniform Clear { vec4 value; } pc;
layout(location = 0) out vec4 color;
void main() { color = pc.value; }
