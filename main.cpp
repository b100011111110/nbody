#include <glad/glad.h>
#include <GLFW/glfw3.h>
#include <cuda_runtime.h>
#include <vector>
#include <iostream>
#include "imgui.h"
#include "imgui_impl_glfw.h"
#include "imgui_impl_opengl3.h"
#include "kernel.h"

const int N = 65536; 
const int TRAIL_LEN = 4000; // 4GB Target

int main() {
    if (!glfwInit()) return -1;
    // Use EGL for better Wayland performance
    glfwWindowHint(GLFW_CONTEXT_CREATION_API, GLFW_EGL_CONTEXT_API);
    GLFWwindow* window = glfwCreateWindow(1280, 720, "144FPS Stable N-Body", NULL, NULL);
    glfwMakeContextCurrent(window);
    gladLoadGLLoader((GLADloadproc)glfwGetProcAddress);
    glfwSwapInterval(0); // Unlock FPS

    // 4GB Memory Allocation
    float4 *d_pos, *d_history; float3 *d_vel, *d_color;
    cudaMalloc(&d_pos, N * sizeof(float4));
    cudaMalloc(&d_vel, N * sizeof(float3));
    cudaMalloc(&d_color, N * sizeof(float3));
    cudaMalloc(&d_history, (size_t)N * TRAIL_LEN * sizeof(float4)); 

    // CPU Pinned Memory (Required for high-speed Async copies)
    float4 *h_pos; float3 *h_color;
    cudaHostAlloc(&h_pos, N * sizeof(float4), cudaHostAllocDefault);
    cudaHostAlloc(&h_color, N * sizeof(float3), cudaHostAllocDefault);

    // Initial random positions
    for(int i=0; i<N; i++) h_pos[i] = {(float)rand()/RAND_MAX*2-1, (float)rand()/RAND_MAX*2-1, 0, 1.0f};
    cudaMemcpy(d_pos, h_pos, N * sizeof(float4), cudaMemcpyHostToDevice);

    // OpenGL Setup
    GLuint vbo, cbo, vao;
    glGenVertexArrays(1, &vao); glBindVertexArray(vao);
    glGenBuffers(1, &vbo); glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, N * sizeof(float4), NULL, GL_STREAM_DRAW);
    glVertexAttribPointer(0, 4, GL_FLOAT, GL_FALSE, 0, 0); glEnableVertexAttribArray(0);
    glGenBuffers(1, &cbo); glBindBuffer(GL_ARRAY_BUFFER, cbo);
    glBufferData(GL_ARRAY_BUFFER, N * sizeof(float3), NULL, GL_STREAM_DRAW);
    glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 0, 0); glEnableVertexAttribArray(1);

    cudaStream_t stream; cudaStreamCreate(&stream);
    int h_idx = 0;

    while (!glfwWindowShouldClose(window)) {
        glfwPollEvents();

        // 1. GPU Pipeline (Async)
        stepPhysics(d_pos, d_vel, d_history, N, h_idx, TRAIL_LEN, 0.01f, 0.001f);
        updateHeatmap(d_vel, d_color, N, 40.0f);
        h_idx = (h_idx + 1) % TRAIL_LEN;

        // 2. High-Speed Copy (Using Pinned Memory to bypass 48 FPS limit)
        cudaMemcpyAsync(h_pos, d_pos, N * sizeof(float4), cudaMemcpyDeviceToHost, stream);
        cudaMemcpyAsync(h_color, d_color, N * sizeof(float3), cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);

        // 3. OpenGL Update
        glBindBuffer(GL_ARRAY_BUFFER, vbo);
        glBufferSubData(GL_ARRAY_BUFFER, 0, N * sizeof(float4), h_pos);
        glBindBuffer(GL_ARRAY_BUFFER, cbo);
        glBufferSubData(GL_ARRAY_BUFFER, 0, N * sizeof(float3), h_color);

        // 4. Draw
        glClearColor(0.01f, 0.01f, 0.02f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT);
        glPointSize(1.5f);
        glDrawArrays(GL_POINTS, 0, N);
        glfwSwapBuffers(window);
    }
    
    cudaFreeHost(h_pos); cudaFreeHost(h_color);
    cudaFree(d_pos); cudaFree(d_vel); cudaFree(d_history);
    return 0;
}
