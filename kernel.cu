#include <stdio.h>
#include <cuda_runtime.h>
#include <stdlib.h>

#define INPUT_DIM 3
#define NUM_SAMPLES 10000
#define R_CONST 8.314f
#define THREADS_PER_BLOCK 256
#define EPOCH 30000
#define LEARNING_RATE 0.05f
#define HIDDEN_DIM 4

float max_P = (10.0f * R_CONST * 500.0f) / 1.0f;

void examination(float nu, float T, float V, float* W1, float* b1, float* W2, float b2);

__global__ void errors_kernel(
	const float* d_inputs, const float* d_weights_hidden_l1, const float* d_biases_hidden_l1,
	const float* d_weights_output_l, const float* d_biases_output_l, float* d_hidden_activated,
	const float* d_targets, float* d_errors, int num_samples)
{
	int sample_idx = blockIdx.x * blockDim.x + threadIdx.x;

	if (sample_idx < num_samples) {
		float hidden_raw[HIDDEN_DIM];

		for (int h = 0; h < HIDDEN_DIM; ++h) {
			float sum = d_biases_hidden_l1[h];
			for (int i = 0; i < INPUT_DIM; ++i) {
				sum += d_inputs[sample_idx * INPUT_DIM + i] * d_weights_hidden_l1[i * HIDDEN_DIM + h];
			}
			hidden_raw[h] = sum;
			d_hidden_activated[sample_idx * HIDDEN_DIM + h] = (sum > 0.0f) ? sum : 0.0f;
		}

		float prediction = d_biases_output_l[0];
		for (int h = 0; h < HIDDEN_DIM; ++h) {
			prediction += d_hidden_activated[sample_idx * HIDDEN_DIM + h] * d_weights_output_l[h];
		}

		d_errors[sample_idx] = d_targets[sample_idx] - prediction;
	}
}

__global__ void update_weights_kernel(
	float* d_weights_hidden_l1, float* d_biases_hidden_l1,
	float* d_weights_output_l, float* d_biases_output_l,
	const float* d_inputs, const float* d_hidden_activated,
	const float* d_errors,
	float learning_rate, int num_samples)
{
	int thread_id = threadIdx.x;

	if (thread_id >= 12 && thread_id < 16) {
		int h = thread_id - 12;
		float gradient_weights_output_l = 0.0f;
		float gradient_bias_output_l = 0.0f;

		for (int s = 0; s < num_samples; ++s) {
			float out_error = d_errors[s];
			gradient_weights_output_l += out_error * d_hidden_activated[s * HIDDEN_DIM + h];
			if (h == 0) gradient_bias_output_l += out_error;
		}

		d_weights_output_l[h] += learning_rate * (gradient_weights_output_l / num_samples);
		if (h == 0) d_biases_output_l[0] += learning_rate * (gradient_bias_output_l / num_samples);
	}

	if (thread_id < 12) {
		int i = thread_id / HIDDEN_DIM;
		int h = thread_id % HIDDEN_DIM;

		float gradient_weights_hidden_l1 = 0.0f;
		float gradient_biases_hidden_l1 = 0.0f;

		for (int s = 0; s < num_samples; ++s) {
			float out_error = d_errors[s];
			float hidden_activated = d_hidden_activated[s * HIDDEN_DIM + h];

			float relu_deriv = (hidden_activated > 0.0f) ? 1.0f : 0.0f;

			float hidden_l_error = out_error * d_weights_output_l[h] * relu_deriv;

			gradient_weights_hidden_l1 += hidden_l_error * d_inputs[s * INPUT_DIM + i];
			if (i == 0) gradient_biases_hidden_l1 += hidden_l_error;
		}

		d_weights_hidden_l1[i * HIDDEN_DIM + h] += learning_rate * (gradient_weights_hidden_l1 / num_samples);
		if (i == 0) d_biases_hidden_l1[h] += learning_rate * (gradient_biases_hidden_l1 / num_samples);
	}
}

int main() {
	int deviceCount = 0;
	cudaGetDeviceCount(&deviceCount);
	if (deviceCount == 0) return 1;
	cudaSetDevice(0);

	size_t inputs_size = NUM_SAMPLES * INPUT_DIM * sizeof(float);
	size_t targets_size = NUM_SAMPLES * sizeof(float);
	size_t hidden_size = NUM_SAMPLES * HIDDEN_DIM * sizeof(float);

	float* h_inputs = (float*)malloc(inputs_size);
	float* h_targets = (float*)malloc(targets_size);

	float h_weights_hidden_l1[INPUT_DIM * HIDDEN_DIM];
	float h_biases_hidden_l1[HIDDEN_DIM];
	float h_weights_output_l[HIDDEN_DIM];
	float h_bias_output_l = 0.0f;

	for (int i = 0; i < INPUT_DIM * HIDDEN_DIM; ++i) h_weights_hidden_l1[i] = ((float)rand() / RAND_MAX) * 0.2f - 0.1f;
	for (int i = 0; i < HIDDEN_DIM; ++i) {
		h_biases_hidden_l1[i] = 0.0f;
		h_weights_output_l[i] = ((float)rand() / RAND_MAX) * 0.2f - 0.1f;
	}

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

	float* d_inputs, * d_targets, * d_errors, * d_hidden_activated;
	float* d_weights_hidden_l1, * d_biases_hidden_l1, * d_weights_output_l, * d_bias_output_l;

	cudaMalloc(&d_inputs, inputs_size);
	cudaMalloc(&d_targets, targets_size);
	cudaMalloc(&d_errors, targets_size);
	cudaMalloc(&d_hidden_activated, hidden_size);

	cudaMalloc(&d_weights_hidden_l1 , INPUT_DIM * HIDDEN_DIM * sizeof(float));
	cudaMalloc(&d_biases_hidden_l1, HIDDEN_DIM * sizeof(float));
	cudaMalloc(&d_weights_output_l, HIDDEN_DIM * sizeof(float));
	cudaMalloc(&d_bias_output_l, sizeof(float));

	cudaMemcpy(d_inputs, h_inputs, inputs_size, cudaMemcpyHostToDevice);
	cudaMemcpy(d_targets, h_targets, targets_size, cudaMemcpyHostToDevice);
	cudaMemcpy(d_weights_hidden_l1, h_weights_hidden_l1, INPUT_DIM * HIDDEN_DIM * sizeof(float), cudaMemcpyHostToDevice);
	cudaMemcpy(d_biases_hidden_l1, h_biases_hidden_l1, HIDDEN_DIM * sizeof(float), cudaMemcpyHostToDevice);
	cudaMemcpy(d_weights_output_l, h_weights_output_l, HIDDEN_DIM * sizeof(float), cudaMemcpyHostToDevice);
	cudaMemcpy(d_bias_output_l, &h_bias_output_l, sizeof(float), cudaMemcpyHostToDevice);

	int threadsPerBlock = THREADS_PER_BLOCK;
	int blocksPerGrid = (NUM_SAMPLES + threadsPerBlock - 1) / threadsPerBlock;

	float learning_rate = LEARNING_RATE;

	printf("Starting non-linear training on RTX GPU CUDA (Hidden Layer: 4 Neurons)...\n\n");

	printf("Learn processing\t");
	for (int epoch = 0; epoch < EPOCH; ++epoch) {
		errors_kernel << <blocksPerGrid, threadsPerBlock >> > (
			d_inputs, d_weights_hidden_l1, d_biases_hidden_l1, d_weights_output_l, d_bias_output_l,
			d_hidden_activated, d_targets, d_errors, NUM_SAMPLES);

		cudaDeviceSynchronize();

		update_weights_kernel << <1, 16 >> > (
			d_weights_hidden_l1, d_biases_hidden_l1, d_weights_output_l, d_bias_output_l,
			d_inputs, d_hidden_activated, d_errors, learning_rate, NUM_SAMPLES);

		cudaDeviceSynchronize();

		if (epoch % 500 == 0 || epoch == EPOCH - 1) {
			printf("\rLearn processing\t%.0f%%", ((float)epoch / (EPOCH - 1)) * 100);
			fflush(stdout);
		}
	}

	cudaDeviceSynchronize();

	cudaMemcpy(h_weights_hidden_l1, d_weights_hidden_l1, INPUT_DIM * HIDDEN_DIM * sizeof(float), cudaMemcpyDeviceToHost);
	cudaMemcpy(h_biases_hidden_l1, d_biases_hidden_l1, HIDDEN_DIM * sizeof(float), cudaMemcpyDeviceToHost);
	cudaMemcpy(h_weights_output_l, d_weights_output_l, HIDDEN_DIM * sizeof(float), cudaMemcpyDeviceToHost);
	cudaMemcpy(&h_bias_output_l, d_bias_output_l, sizeof(float), cudaMemcpyDeviceToHost);

	printf("\nTraining complete!\n");

	examination(1.0f, 1.0f, 1.0f,
		h_weights_hidden_l1, h_biases_hidden_l1, h_weights_output_l, h_bias_output_l);
	

	cudaFree(d_inputs); cudaFree(d_targets); cudaFree(d_errors); cudaFree(d_hidden_activated);
	cudaFree(d_weights_hidden_l1); cudaFree(d_biases_hidden_l1); cudaFree(d_weights_output_l); cudaFree(d_bias_output_l);
	free(h_inputs); free(h_targets);

	return 0;
}

void examination(float nu, float T, float V, float* W1, float* b1, float* W2, float b2) {
	float true_P = (nu * R_CONST * T) / V;
	float true_P_normalized = true_P / max_P;

	float norm_inputs[3] = { nu / 10.0f, T / 500.0f, V / 10.0f };

	float h_activated[HIDDEN_DIM];
	for (int h = 0; h < HIDDEN_DIM; ++h) {
		float sum = b1[h];
		for (int i = 0; i < INPUT_DIM; ++i) {
			sum += norm_inputs[i] * W1[i * HIDDEN_DIM + h];
		}
		h_activated[h] = (sum > 0.0f) ? sum : 0.0f; // ReLU
	}


	float cpu_prediction = b2;
	for (int h = 0; h < HIDDEN_DIM; ++h) {
		cpu_prediction += h_activated[h] * W2[h];
	}

	printf("--- Test Case: nu=%.1f, T=%.1f, V=%.1f ---\n", nu, T, V);
	printf("Network Prediction in Pascals:   %f\n", cpu_prediction * max_P);
	printf("True Physical P in Pascals:      %f\n\n", true_P);
}