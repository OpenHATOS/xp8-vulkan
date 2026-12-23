#version 450
// GLSL has no initial values for outputs. The test adds the constant 0.25 as
// the initial value of `color` to the SPIR-V.
layout(location = 0) out float color;
void main() {
    if (gl_FragCoord.x < 0.25)
        color = 0.5;
}
