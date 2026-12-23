#version 450
#extension GL_EXT_multiview : require
layout(location = 0) out vec4 color;
void main() {
    gl_Position = vec4(gl_VertexIndex, gl_ViewIndex, 0.0, 1.0);
    color = vec4(gl_ViewIndex);
}
