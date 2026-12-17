#pragma once
#include <cstddef>
/*Estructuras para definir operaciones, asi no replicamos codigo. Su esquema sera la operacion correspondiente 
 * (una suma, un producto, una comparacion de mayor o de menor...) y la inicializacion del caso base*/
struct Sumar{
	template <typename T>
	__device__ T operator()(T a, T b) const{
		return a + b;
	}

	template <typename T>
	static constexpr T inicializar() {
		return T{}; //0
	}

};


struct Restar{
	template <typename T>
	__device__ T operator()(T a, T b) const{
		return a - b;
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

struct Division{
	template <typename T>
	__device__ double operator()(T a, T b){
		return static_cast<double>(a) / static_cast<double>(b);
	}

	static constexpr double inicializar(){
		return double(1);
	}
};
