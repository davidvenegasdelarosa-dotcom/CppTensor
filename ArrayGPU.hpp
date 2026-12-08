//Clase de Array para la vram (GPU). Asi evitamos mantener metodos de cpu en la gpu
#include <cstddef>
#include <cuda_runtime.h>
#include "Array.hpp"

template <typename T>
struct ArrayGPU{
	private:
	T* v; //El array con los datos
	size_t tam; //El tamaño del array
	size_t Nbloque;

	size_t numeroBloques() const; //Devuelve el numero de bloques	

	public:
	//Constructores y destructor
	
	ArrayGPU(size_t); //Solo con tamaño del array

	ArrayGPU(size_t, T); //Con inicializacion de datos
	
	~ArrayGPU();

	//Resto de metodos
	
	void copyToGpu(const Array<T>&) const; //Copia los valores de un array, almacenado en la memoria ram, a la memoria vram
	
	void copyFromGpu(Array<T>&) const; //Inversa del metodo anterior
};

//Implementacion de metodos privados

//Este kernel rellena el array con un valor dado
template <typename T>
__global__ void fill(T* v, size_t tam, T valor){ 
	size_t i = blockIdx.x*blockDim.x + threadIdx.x;
	if (i < tam) v[i] = valor;
}

template <typename T>
size_t ArrayGPU<T>::numeroBloques() const {
	return (this->tam%1024 == 0) ? this->tam/1024 : 1+this->tam/1024;
}

//Implementacion de constructores y destructor

template <typename T>
ArrayGPU<T>::ArrayGPU(size_t n): v(nullptr), tam(n), Nbloque(numeroBloques()){
	cudaMalloc((void**)&v, n*sizeof(T));
}

template <typename T>
ArrayGPU<T>::ArrayGPU(size_t n, T valor): v(nullptr), tam(n), Nbloque(numeroBloques()){
	cudaMalloc((void**)&v, n*sizeof(T));
	fill<<<this->Nbloque, 1024>>>(v, tam, valor);
}	

template <typename T>
ArrayGPU<T>::~ArrayGPU(){
	cudaFree(v);
}

//Implementacion del resto de metodos

template <typename T>
void ArrayGPU<T>::copyToGpu(const Array<T>& host) const{
	if(host.getSize() != this->tam) throw std::out_of_range("Tamaño invalido");
	cudaMemcpy(this->v, host.getArray(), this->tam*sizeof(T), cudaMemcpyHostToDevice);
}

template <typename T>
void ArrayGPU<T>::copyFromGpu(Array<T>& host) const{
	if(host.getSize() != this->tam) throw std::out_of_range("Tamaño invalido");
	cudaMemcpy(host.getArray(), this->v, this->tam*sizeof(T), cudaMemcpyDeviceToHost);
}

