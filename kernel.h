#pragma once
#include <cuda_runtime.h>

void stepPhysics(float4* d_pos, float3* d_vel, float4* d_history, int n, int h_idx, int h_len, float dt, float gravity);
void updateHeatmap(float3* d_vel, float3* d_colors, int n, float intensity);
