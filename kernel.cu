#include "kernel.h"
#include <device_launch_parameters.h>

#define SOFTENING 1e-9f
#define BLOCK_SIZE 256

__global__ void nbody_trail_kernel(float4* pos, float3* vel, float4* history, int n, int h_idx, int h_len, float dt, float gravity) {
    extern __shared__ float4 shPos[];
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    float4 myPos = pos[i];
    history[i * h_len + h_idx] = myPos; // Record to 4GB buffer

    float3 acc = {0.0f, 0.0f, 0.0f};
    for (int tile = 0; tile < (n + BLOCK_SIZE - 1) / BLOCK_SIZE; tile++) {
        shPos[threadIdx.x] = pos[tile * BLOCK_SIZE + threadIdx.x];
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < BLOCK_SIZE; j++) {
            float3 r = {shPos[j].x - myPos.x, shPos[j].y - myPos.y, shPos[j].z - myPos.z};
            float distSqr = r.x*r.x + r.y*r.y + r.z*r.z + SOFTENING;
            float invDist = rsqrtf(distSqr);
            float s = shPos[j].w * gravity * (invDist * invDist * invDist);
            acc.x += s * r.x; acc.y += s * r.y; acc.z += s * r.z;
        }
        __syncthreads();
    }

    float3 v = vel[i];
    v.x += acc.x * dt; v.y += acc.y * dt;
    float nX = myPos.x + v.x * dt; float nY = myPos.y + v.y * dt;

    if (nX > 1.0f || nX < -1.0f) { v.x *= -1.0f; nX = (nX > 1.0f) ? 1.0f : -1.0f; }
    if (nY > 1.0f || nY < -1.0f) { v.y *= -1.0f; nY = (nY > 1.0f) ? 1.0f : -1.0f; }

    pos[i] = make_float4(nX, nY, 0.0f, myPos.w);
    vel[i] = v;
}

__global__ void heatmap_gpu_kernel(float3* vel, float3* color, int n, float intensity) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float speed = sqrtf(vel[i].x * vel[i].x + vel[i].y * vel[i].y);
    float t = fminf(speed * intensity, 1.0f);
    color[i] = make_float3(t, 0.2f, 1.0f - t);
}

void stepPhysics(float4* d_pos, float3* d_vel, float4* d_history, int n, int h_idx, int h_len, float dt, float gravity) {
    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    nbody_trail_kernel<<<blocks, BLOCK_SIZE, BLOCK_SIZE * sizeof(float4)>>>(d_pos, d_vel, d_history, n, h_idx, h_len, dt, gravity);
}

void updateHeatmap(float3* d_vel, float3* d_colors, int n, float intensity) {
    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    heatmap_gpu_kernel<<<blocks, BLOCK_SIZE>>>(d_vel, d_colors, n, intensity);
}
