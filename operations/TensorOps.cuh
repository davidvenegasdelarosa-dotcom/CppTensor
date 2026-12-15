/*En esta libreria tendremos diferentes operaciones a aplicar sobre tensores; como es el caso de la media, el sumatorio... entre otros*/
#pragma once
#include <cuda_runtime.h>
#include "../TensorGPU.cuh"
#include "../ArrayGPU.cuh"
#include <stdexcept>
#include <limits>
#define HILOS 1024

/*En esta libreria se vera las variables inf y sup, las cuales indican el limite inferior y el limite superior, en caso de que no queramos aplicar la operacion indicada a todos los elementos del tensor.
 * Si no se indica sus valores, el limite inferior sera 0 y el limite superior sera el numero de elementos del tensor*/

//Kernel cuda

//Kernel general que hace un recorrido en arbol del tensor y aplica una operacion determinada
template <typename T, typename Operacion>
__global__ void recorridoArbolCUDA(const T* A, T* parcial, size_t inf, size_t sup, Operacion op, T base){
	size_t indice = blockIdx.x * blockDim.x + threadIdx.x + inf; //Indice para acceder a los elementos de A
	size_t hilo = threadIdx.x;
	__shared__ T cache[HILOS]; //Guardaremos en este array el sumatorio parcial de cada bloque, el resultado final estara en cache[0]
	//Inicializamos cache
	cache[hilo] = (indice < sup) ? A[indice] : base;

	__syncthreads(); //Barrera para impedir continuar sin haber terminado, todos los hilos del bloque, la seccion anterior
	
	for(size_t i = blockDim.x/2; i > 0; i>>=1){
		if(hilo < i) cache[hilo] = op(cache[hilo], cache[hilo + i]); //Operacion especifica. Por ejemplo, para un sumatorio, op sera una suma
		__syncthreads();
	}
	//Guardamos el resultado de este bloque
	if(hilo == 0) parcial[blockIdx.x] = cache[hilo];
}

//Auxiliar al anterior para recuperar la solucion
template <typename T, typename Operacion>
__global__ void recuperarSolucionCUDA(T* resul, size_t tam, Operacion op, T base){
	size_t hilo = threadIdx.x;
	__shared__ T cache[HILOS];
	for(size_t i = hilo; i < tam; i += blockDim.x) base = op(base, resul[i]); //Se usara en caso de que 1024 <= tam

	cache[hilo] = base;
	
	__syncthreads();

	for(size_t i = blockDim.x/2; i > 0; i>>=1){
		if(hilo < i) cache[hilo]  = op(cache[hilo], cache[hilo +i]);
		__syncthreads();
	}
	//Finalmente, el resultado final estara en resul[0]
	if(hilo == 0) resul[0] = cache[0];
}

//Cabeceras de las funciones que vamos a usar

template <typename T>
T sumatorio(const TensorGPU<T>& A, size_t inf = 0, size_t sup = 0);

template <typename T>
double media(const TensorGPU<T>& A, size_t inf = 0, size_t sup = 0); //Calcula la media del tensor

template <typename T>
T maximo(const TensorGPU<T>& A, size_t inf = 0, size_t sup = 0); //Calcula el maximo del tensor

template <typename T>
T minimo(const TensorGPU<T>& A, size_t inf = 0, size_t sup = 0);

template <typename T>
T productorio(const TensorGPU<T>& A, size_t inf = 0, size_t sup = 0); //Lo he metido por capricho; sin embargo, su uso no es recomendable, debido al alto peligro de desbordamiento

inline size_t calcularBloques(size_t);

/*Estructuras para definir operaciones, asi no replicamos codigo. Su esquema sera la operacion correspondiente 
 * (una suma, un producto, una comparacion de mayor o de menor...) y la inicializacion del caso base*/
struct Sumatorio{
	template <typename T>
	__device__ T operator()(T a, T b) const{
		return a + b;
	}

	template <typename T>
	static constexpr T inicializar() {
		return T{};
	}

};

struct Maximo{
	template <typename T>
	__device__ T operator()(T a, T b) const{
		return (a < b) ? b : a;
	}

	template <typename T>
	static constexpr T inicializar() {
		return std::numeric_limits<T>::lowest();
	}

};

struct Minimo{
	template <typename T>
	__device__ T operator()(T a, T b) const{
		return (a < b) ? a : b;
	}

	template <typename T>
	static constexpr T inicializar(){
		return std::numeric_limits<T>::max();
	};

};

struct Productorio{
	template <typename T>
	__device__ T operator()(T a, T b) const{
		return a * b;
	}

	template <typename T>
	static constexpr T inicializar(){
		return T(1);
	}
};

//Funciones que llamaremos nosotros

template <typename T, typename Operacion>
T general(const TensorGPU<T>& A, size_t inf, size_t sup, Operacion op){
	if(sup == 0) sup = A.getDato().getSize(); //Significa que no han especificado el limite superior, asi que ponemos el limite maximo
	if(inf < sup && sup <= A.getDato().getSize()){ //Comprobamos que no estemos usando un intervalo invalido
		size_t nElementos = sup - inf;
		size_t bloques = calcularBloques(nElementos);
		ArrayGPU<T> resul(bloques);
		T base = Operacion::template inicializar<T>();
		recorridoArbolCUDA<<<bloques, HILOS>>>(A.getDato().getArray(), resul.getArray(), inf, sup, op, base);
		comprobarError();
		recuperarSolucionCUDA<<<1, HILOS>>>(resul.getArray(), bloques, op, base);
		comprobarError();
		T solucion;
		cudaError_t error = cudaMemcpy(&solucion, resul.getArray(), sizeof(T), cudaMemcpyDeviceToHost);
		if(error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
		return solucion;
	} throw std::invalid_argument("Intervalo invalido");
}

template <typename T>
T sumatorio(const TensorGPU<T>& A, size_t inf, size_t sup){
	return general(A, inf, sup, Sumatorio{});
}

template <typename T>
double media(const TensorGPU<T>& A, size_t inf, size_t sup){
	if(sup == 0) sup = A.getDato().getSize();
	T total = general(A, inf, sup, Sumatorio{});
	return static_cast<double>(total) / static_cast<double>(sup - inf); //No hay peligro con el intervalo, ya que ya hubiese saltado una excepcion en el metodo general
}

template <typename T>
T maximo(const TensorGPU<T>& A, size_t inf, size_t sup){
	return general(A, inf, sup, Maximo{});
}

template <typename T>
T minimo(const TensorGPU<T>& A, size_t inf, size_t sup){
	return general(A, inf, sup, Minimo{});
}

template <typename T>
T productorio(const TensorGPU<T>& A, size_t inf, size_t sup){
	return general(A, inf, sup, Productorio{});
}

//Funcion auxiliar para calcular el numero de bloques a lanzar
inline size_t calcularBloques(size_t c){
	return (c/HILOS) + (c % HILOS != 0);
}
