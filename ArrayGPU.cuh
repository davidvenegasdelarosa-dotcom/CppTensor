//Clase de Array para la vram (GPU). Asi evitamos mantener metodos de cpu en la gpu
#pragma once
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
	
	void comprobarError() const; //Esta funcion comprueba que no haya ocurrido algun error en la ultima llamada a un kernel cuda. En caso de haberlo, lanza una excepcion
	
	void comprobarEjecucion() const; //Similar al anterior, pero comprueba toda la ejecucion de la gpu, buscando algun acceso ilegal en memoria

	public:
	//Constructores y destructor
	
	ArrayGPU(size_t); //Solo con tamaño del array

	ArrayGPU(size_t, T); //Con inicializacion de datos
	
	ArrayGPU(const ArrayGPU<T>&); //Constructor por copia de GPU

	ArrayGPU(const Array<T>&); //Constructor por copia de CPU
	
	ArrayGPU(ArrayGPU<T>&&) noexcept; //Constructor por copia por movimiento
	
	~ArrayGPU();

	//Resto de metodos
	
	ArrayGPU<T>& operator=(const ArrayGPU<T>&); //Metodo de copia con sobrecarga de operador
	
	ArrayGPU<T>& operator=(const Array<T>&); //Metodo de copia pero con un array de cpu
	
	ArrayGPU<T>& operator=(ArrayGPU<T>&&) noexcept; //Operador de asignacion por movimiento

	const T* getArray() const;

	T* getArray();

	size_t getSize() const;

	size_t getNbloque() const;

	void fill(T); //Rellena el array con un dato dado


};

//Implementacion de metodos privados

template <typename T>
void ArrayGPU<T>::comprobarError() const{
	cudaError_t error = cudaGetLastError();
	if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

template <typename T>
void ArrayGPU<T>::comprobarEjecucion() const{
	cudaError_t error = cudaDeviceSynchronize();
	if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

//Este kernel rellena el array con un valor dado
template <typename T>
__global__ void fillCUDA(T* v, size_t tam, T valor){ 
	size_t i = blockIdx.x*blockDim.x + threadIdx.x;
	if (i < tam) v[i] = valor;
}

template <typename T>
size_t ArrayGPU<T>::numeroBloques() const{
	return (this->tam%1024 == 0) ? this->tam/1024 : 1+this->tam/1024; //Suponemos un uso de bloques de tamaño fijo de 1024 hilos
}

//Implementacion de constructores y destructor

template <typename T>
ArrayGPU<T>::ArrayGPU(size_t n): v(nullptr), tam(n), Nbloque(numeroBloques()){
	if(n != 0){
		cudaError_t error = cudaMalloc((void**)&v, n*sizeof(T));
		if(error != cudaSuccess){ //Controlamos que no haya ningun error en la reserva de memoria 
			cudaFree(v);
			throw std::runtime_error(cudaGetErrorString(error));
		}
	}
}

template <typename T>
ArrayGPU<T>::ArrayGPU(size_t n, T valor): v(nullptr), tam(n), Nbloque(numeroBloques()){
	if(n != 0){
		cudaError_t error = cudaMalloc((void**)&v, n*sizeof(T));
		if(error != cudaSuccess){
			cudaFree(v);
			throw std::runtime_error(cudaGetErrorString(error));
		}	

		fillCUDA<<<this->Nbloque, 1024>>>(v, tam, valor); //Rellenamos el array con el valor
		try{
			comprobarError();
		} catch(...){
			cudaFree(v);
			throw;
		}
	}
}	

template <typename T>
ArrayGPU<T>::ArrayGPU(const ArrayGPU<T>& A): v(nullptr), tam(A.getSize()), Nbloque(numeroBloques()){
	if(this->tam != 0){
		cudaError_t error = cudaMalloc((void**)&v, this->tam*sizeof(T));
		if(error != cudaSuccess){
			cudaFree(v);
			throw std::runtime_error(cudaGetErrorString(error));
		}

		try{	
			*this = A;
		}
		catch(...){
			cudaFree(v);
			v = nullptr;
			throw;
		}
	}
}

template <typename T>
ArrayGPU<T>::ArrayGPU(const Array<T>& A): v(nullptr), tam(A.getSize()), Nbloque(numeroBloques()){
	if(this->tam != 0){
		cudaError_t error = cudaMalloc((void**)&v, this->tam*sizeof(T));
		if(error != cudaSuccess){
			cudaFree(v);
			throw std::runtime_error(cudaGetErrorString(error));
		}
		//Para no duplicar codigo, reciclaremos el operador = ya implementado, pero al ser este un constructor, necesitaremos liberar la memoria en cuda en caso de lanzar una excepcion
		try{
			*this = A;
		}
		catch(...){
			cudaFree(v);
			v = nullptr;
			throw;
		}
	}
}

template <typename T>
ArrayGPU<T>::ArrayGPU(ArrayGPU<T>&& A) noexcept: v(A.v), tam(A.tam), Nbloque(A.Nbloque){
	A.v = nullptr;
	A.tam = 0;
	A.Nbloque = 0;
}

template <typename T>
ArrayGPU<T>::~ArrayGPU(){
	if(this->v != nullptr) cudaFree(v); //Liberamos la memoria vram
}

//Implementacion del resto de metodos

template <typename T>
ArrayGPU<T>& ArrayGPU<T>::operator=(const Array<T>& A){
	if(A.getSize() != this->tam) throw std::out_of_range("Tamaño invalido");
	
	if(this->tam == 0) return *this; //No hay nada que copiar

	cudaError_t error = cudaMemcpy(this->v, A.getArray(), this->tam*sizeof(T), cudaMemcpyHostToDevice);
	if(error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));

	return *this;
}


template <typename T>
ArrayGPU<T>& ArrayGPU<T>::operator=(const ArrayGPU<T>& A){
	if(this == &A) return *this;

	if(this->tam != A.tam) throw std::out_of_range("Tamaño invalido");

	if(this->tam == 0) return *this; //Es innecesario copiar los elementos de ambos si el tamaño es 0 (significa que no hay nada que copiar)

	cudaError_t error = cudaMemcpy(this->v, A.v, this->tam*sizeof(T), cudaMemcpyDeviceToDevice);
	if(error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
	return *this;
}

template <typename T>
ArrayGPU<T>& ArrayGPU<T>::operator=(ArrayGPU<T>&& A) noexcept{
	if(this == &A) return *this;
	if(this->v != nullptr) cudaFree(this->v);
	this->v = A.v;
	this->tam = A.tam;
	this->Nbloque = A.Nbloque;
	A.v = nullptr;
	A.tam = 0;
	A.Nbloque = 0;
	return *this;
}

template <typename T>
size_t ArrayGPU<T>::getSize() const{
	return this->tam;
}


template <typename T>
const T* ArrayGPU<T>::getArray() const{
	return this->v;
}

template <typename T>
T* ArrayGPU<T>::getArray(){
	return this->v;
}

template <typename T>
size_t ArrayGPU<T>::getNbloque() const{
	return this->Nbloque;
}

//Implementacion de un metodo de la libreria de Array.hpp
template <typename T>
Array<T>& Array<T>::operator=(const ArrayGPU<T>& A){
	T* nuevo = new T[A.getSize()];
	cudaError_t error = cudaMemcpy(nuevo, A.getArray(), A.getSize()*sizeof(T), cudaMemcpyDeviceToHost);

	if(error != cudaSuccess){
		delete[] nuevo; 
		throw std::runtime_error(cudaGetErrorString(error));
	}

	delete[] this->v;
	this->v = nuevo;
	this->tam = A.getSize();
	return *this;
}

template <typename T>
void ArrayGPU<T>::fill(T valor){
	if(this->tam != 0){
		fillCUDA<<<this->Nbloque, 1024>>>(this->v, this->tam, valor);
		comprobarError(); //Comprobamos un posible error ocurrido en fill
	}
}
