#version 450
layout(location = 0) out float color;
void main() {
    color = 0.25;
    if (gl_FragCoord.x < 0.25)
        color = 0.5;
}
