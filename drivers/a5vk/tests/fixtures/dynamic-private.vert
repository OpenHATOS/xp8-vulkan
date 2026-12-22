#version 450
vec2 corners[3];
void main() {
    corners[0] = vec2(-0.37, -0.62);
    corners[1] = vec2(0.81, -0.49);
    corners[2] = vec2(0.14, 0.72);
    uint index = uint(gl_VertexIndex) % 3u;
    gl_Position = vec4(corners[index], 0.25, 1.0);
}
