#pragma once
#include <cstddef>
#include <stdexcept>

inline constexpr size_t HILOS = 1024;

//Funcion auxiliar para calcular el numero de bloques a lanzar
inline size_t calcularBloques(size_t c){
	return (c/HILOS) + (c % HILOS != 0);
}

inline void comprobarError(){
	cudaError_t error = cudaGetLastError();
	if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

inline void comprobarEjecucion(){
	cudaError_t error = cudaDeviceSynchronize();
	if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
