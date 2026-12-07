//Clase de Array para la vram (GPU). Asi evitamos mantener metodos de cpu en la gpu
#include <cstddef>
#include <cuda_runtime.h>
#include <"Array.hpp">

template <typename T>
struct ArrayGPU{
	private:
	T* v; //El array con los datos
	size_t tam; //El tamaño del array
	size_t Nbloque;
	size_t Nhilo;

	size_t numeroBloques() const; //Devuelve el numero de bloques
	
	size_t numeroHilos() const;

	__global__ void fill(T*, T); //Funcion auxiliar para rellenar el array con un valor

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

template <typename T>
__global__ void (T* v, size_t tam, T valor){
	int i = blockIdx.x*blockDim.x + threadIdx.x;
	if (i < tam) v[i] = valor;
}

template <typename T>
size_t ArrayGPU<T>::numeroBloques() const {
	return 1+this->tam/1024; //Un solo bloque tiene un maximo de 1024 hilos.
}

template <typename T>
size_t ArrayGPU<T>::numeroHilos() const{
	return Nhilo%1024;
}

//Implementacion de constructores y destructor

template <typename T>
ArrayGPU<T>::ArrayGPU(size_t n): v(nullptr), tam(n), Nbloque(numeroBloques()), Nhilo(numeroHilos()){
	cudaMalloc((void**)&v, n*sizeof(T));
}

template <typename T>
ArrayGPU<T>::ArrayGPU(size_t n, T valor): v(nullptr), tam(n){
	cudaMalloc((void**)&v, n*sizeof(size_t));
	fill<<<this->Nbloque, 1024>>>(v, tam, valor);
}	

template <typename T>
ArrayGPU<T>::~ArrayGPU(){
	cudaFree(v);
}

//Implementacion del resto de metodos

template <typename T>
void ArrayGPU<T>::copyToGpu(const Array<T>& host) const{
	cudaMemcpy(host.getArray(), this->v, this->tam*sizeof(T), cudaMemcpyHostToDevice);
}

template <typename T>
void ArrayGPU<T>::copyFromGpu(Array<T>& host) const{
	cudaMemcpy(host.getArray(), this->v, this->tam*sizeof(T), cudaMemcpyDeviceToHost);
}

