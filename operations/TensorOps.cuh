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

//Cabeceras de las funciones
template <typename T>
T sumatorio(const TensorGPU<T>& A, size_t inf, size_t sup);

template <typename T>
T media(const TensorGPU<T>& A, size_t inf, size_t sup); //Calcula la media del tensor

template <typename T>
T maximo(const TensorGPU<T>& A, size_t inf, size_t sup); //Calcula el maximo del tensor

template <typename T, typename Operacion>
T general(const TensorGPU<T>& A, size_t inf = 0, size_t sup = 0, Operacion op, T base);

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

	template <typename T>
	T core(const TensorGPU<T>& A, const ArrayGPU<T>& resul, size_t inf, size_t sup) const{
		T base = inicializar<T>();
		//No podemos crear un array compartido de un tamaño que no se conoce en tiempo de compilacion, asi que usamos el arrayGPU y luego lo liberamos
		recorridoArbolCUDA<<<resul.getSize(), HILOS>>>(A.getDato().getArray(), resul.getArray(), inf, sup, Sumatorio{}, base);
		comprobarError();
		recuperarSolucionCUDA<<<1, HILOS>>>(resul.getArray(), resul.getSize(), Sumatorio{}, base);
		comprobarError();
		//Recuperamos el valor
		T sum;
		cudaError_t error = cudaMemcpy(&sum, resul.getArray(), sizeof(T), cudaMemcpyDeviceToHost);
		if(error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
		return sum;
}
	}

};

struct Media{
	template <typename T>
	__device__ T operator()(T a, T b) const{
		return a + b;
	}

	template <typename T>
	static constexpr T inicializar(){
		return T{};
	}

	template <typename T>
	double core(const TensorGPU<T>& A, const ArrayGPU<T>& resul, size_t inf, size_t sup){
		//Calculamos el sumatorio del tensor y la dividimos entre el numero de elementos
		T base = inicializar<T>();
		recorridoArbolCUDA<<<resul.getSize(), HILOS>>>(A.getDato().getArray(), resul.getArray(), inf, sup, Media{}, base);
		comprobarError();
		recuperarSolucion<<<1, HILOS>>>(resul.getArray(), resul.getSize(), Media{}, base);
		comprobarError();
		T sum;
		cudaError_t error = cudaMemcpy(&sum, resul.getArray(), sizeof(T), cudaMemcpyDeviceToHost);
		if(error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
		return static_cast<double>(sum) / static_cast<double>(sup - inf);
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

	template <typename T>
	T core(const TensorGPU<T>& A, const ArrayGPU<T>& resul, size_t inf, size_t sup){
		T base = inicializar<T>();
		recorridoArbolCUDA<<<resul.getSize(), HILOS>>>(A.getDato().getArray(), resul.getArray(), inf, sup, Maximo{}, base);
		comprobarError();
		recuperarSolucionCUDA<<<1, HILOS>>>(resul.getArray(), resul.getSize(), Maximo{}, base);
		comprobarError();
		T maximo;
		cudaError_t error = cudaMemcpy(&maximo, resul.getArray(), sizeof(T), cudaMemcpyDeviceToHost);
		if(error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
		return maximo;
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

	template <typename T>
	T core(const TensorGPU<T>& A, const ArrayGPU<T>& resul, size_t inf, size_t sup){
		T base = inicializar<T>();
		recorridoArbolCUDA<<<resul.getSize(), HILOS>>>(A.getDato().getArray(), resul.getArray(), inf, sup, Maximo{}, base);
		comprobarError();
		recuperarSolucionCUDA<<<1, HILOS>>>(resul.getArray(), resul.getSize(), Maximo{}, base);
		comprobarError();
		T minimo;
		cudaError_t error = cudaMemcpy(&minimo, resul.getArray(), sizeof(T), cudaMemcpyDeviceToHost);
		if(error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
		return minimo;
	}
};

struct Producto{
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
		return op.core(A, resul, inf, sup);
	} throw std::invalid_argument("Intervalo invalido");
}

template <typename T>
T sumatorio(const TensorGPU<T>& A, size_t inf, size_t sup){
	return general(A, inf, sup, Sumatorio{});
}

template <typename T>
double media(const TensorGPU<T>& A, size_t inf, size_t sup){
	return general(A, inf, sup, Media{});
}

template <typename T>
T maximo(const TensorGPU<T>& A, size_t inf, size_t sup){
	return general(A, inf, sup, Maximo{});
}

template <typename T>
T minimo(const TensorGPU<T>& A, size_t inf, size_t sup){
	return general(A, inf, sup, Minimo{});
}

//Funcion auxiliar para calcular el numero de bloques a lanzar
inline size_t calcularBloques(size_t c){
	return (c/HILOS) + (c % HILOS != 0);
}
