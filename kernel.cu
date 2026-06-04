#include <stdio.h>
#include <cuda_runtime.h>
#include <stdlib.h>

#define INPUT_DIM 3
#define NUM_SAMPLES 10000
#define R_CONST 8.314f
#define THREADS_PER_BLOCK 512

float max_P = (10.0f * R_CONST * 500.0f) / 1.0f;

void examination(float nu, float T, float V, float* weights, float bias);

__global__ void errors_kernel(
	const float* d_inputs, const float* d_weights, const float* d_biases,
	const float* d_targets, float* d_errors, int num_samples)
{
	int sample_idx = blockIdx.x * blockDim.x + threadIdx.x;

	if (sample_idx < num_samples) {

		float prediction = 0.0f;
		prediction += d_inputs[sample_idx * INPUT_DIM + 0] * d_weights[0]; // nu
		prediction += d_inputs[sample_idx * INPUT_DIM + 1] * d_weights[1]; // T
		prediction += d_inputs[sample_idx * INPUT_DIM + 2] * d_weights[2]; // V
		prediction += d_biases[0];

		float target = d_targets[sample_idx];


		d_errors[sample_idx] = target - prediction;
	}
}

__global__ void update_weights_kernel(
	float* d_weights,
	float* d_biases,
	const float* d_inputs,
	const float* d_errors,
	float learning_rate,
	int num_samples)
{
	int thread_id = threadIdx.x;

	float gradient_sum = 0.0f;

	for (int s = 0; s < num_samples; ++s) {
		float err = d_errors[s];
		float input_val;
		if (thread_id < 3) {
			input_val = d_inputs[s * INPUT_DIM + thread_id];
		}
		else {
			input_val = 1.0f;
		}

		gradient_sum += err * input_val;
	}

	if (thread_id < 3) {
		d_weights[thread_id] += learning_rate * (gradient_sum / num_samples);
	}
	else {
		d_biases[0] += learning_rate * (gradient_sum / num_samples);
	}
}

int main() {
	int deviceCount = 0;
	cudaGetDeviceCount(&deviceCount);
	if (deviceCount == 0) return 1;
	cudaSetDevice(0);

	size_t inputs_size = NUM_SAMPLES * INPUT_DIM * sizeof(float);
	size_t targets_size = NUM_SAMPLES * sizeof(float);

	float* h_inputs = (float*)malloc(inputs_size);
	float* h_targets = (float*)malloc(targets_size);
	float h_weights[3] = { 0.1f , -0.1f , 0.2f };
	float h_bias = 0.0f;

	for (int i = 0; i < NUM_SAMPLES; ++i) {
		float nu = 1.0f + (rand() % 9);
		float T = 200.0f + (rand() % 300);
		float V = 1.0f + (rand() % 9);

		h_inputs[i * INPUT_DIM + 0] = nu / 10.0f;
		h_inputs[i * INPUT_DIM + 1] = T / 500.0f;
		h_inputs[i * INPUT_DIM + 2] = V / 10.0f;

		float P = (nu * R_CONST * T) / V;
		h_targets[i] = P / max_P;
	}

	float* d_inputs, * d_weights, * d_biases, * d_targets, * d_errors;
	cudaMalloc(&d_inputs, inputs_size);
	cudaMalloc(&d_targets, targets_size);
	cudaMalloc(&d_weights, 3 * sizeof(float));
	cudaMalloc(&d_biases, sizeof(float));
	cudaMalloc(&d_errors, NUM_SAMPLES * sizeof(float));

	cudaMemcpy(d_inputs, h_inputs, inputs_size, cudaMemcpyHostToDevice);
	cudaMemcpy(d_targets, h_targets, targets_size, cudaMemcpyHostToDevice);
	cudaMemcpy(d_weights, h_weights, 3 * sizeof(float), cudaMemcpyHostToDevice);
	cudaMemcpy(d_biases, &h_bias, sizeof(float), cudaMemcpyHostToDevice);

	int threadsPerBlock = THREADS_PER_BLOCK;
	int blocksPerGrid = (NUM_SAMPLES + threadsPerBlock - 1) / threadsPerBlock;

	float learning_rate = 0.001f;

	printf("Starting training on RTX GPU CUDA...\n");

	for (int epoch = 0; epoch < 10000; ++epoch) {
		errors_kernel << <blocksPerGrid, threadsPerBlock >> > (
			d_inputs, d_weights, d_biases, d_targets, d_errors, NUM_SAMPLES);

		update_weights_kernel << <1, 4 >> > (
			d_weights, d_biases, d_inputs, d_errors, learning_rate, NUM_SAMPLES);
	}

	cudaDeviceSynchronize();

	cudaMemcpy(h_weights, d_weights, 3 * sizeof(float), cudaMemcpyDeviceToHost);
	cudaMemcpy(&h_bias, d_biases, sizeof(float), cudaMemcpyDeviceToHost);

	printf("\nTraining complete!\n");
	printf("Resulting Weights:\n");
	printf("w_nu (amount of substance): %f\n", h_weights[0]);
	printf("w_T  (temperature):         %f\n", h_weights[1]);
	printf("w_V  (volume):              %f\n", h_weights[2]);
	printf("Bias (shift):               %f\n\n", h_bias);

	
	examination(1.0f, 1.0f, 1.0f, h_weights, h_bias);
	

	cudaFree(d_inputs); cudaFree(d_targets); cudaFree(d_weights); cudaFree(d_biases); cudaFree(d_errors);
	free(h_inputs); free(h_targets);

	return 0;
}

void examination(float nu, float T, float V, float* weights, float bias) {
	float true_P = (nu * R_CONST * T) / V;
	float true_P_normalized = true_P / max_P;

	float norm_nu = nu / 10.0f;
	float norm_T = T / 500.0f;
	float norm_V = V / 10.0f;

	float cpu_prediction = norm_nu * weights[0] + norm_T * weights[1] + norm_V * weights[2] + bias;

	printf("Network Prediction (normalized): %f\n", cpu_prediction);
	printf("True Physical P (normalized):    %f\n", true_P_normalized);

	printf("Network Prediction in Pascals:   %f\n", cpu_prediction * max_P);
	printf("True Physical P in Pascals:      %f\n", true_P);
}