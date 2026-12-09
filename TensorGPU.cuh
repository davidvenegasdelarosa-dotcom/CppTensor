/*Esta libreria implementa, partiendo de la libreria de array para gpu ya implementada, un tensor para la gpu (un array de n dimensiones)*/
#include <cstddef>
#include "ArrayGPU.cuh"
#include <cuda_realtime.h>

template <typename T>
struct TensorGPU: private Dimension{
	private:
		ArrayGPU<T> dato; //El array que se almacena en la vram, asi que usamos el tad ArrayGPU
		//Array<size_t> dimension; Recordemos que tenemos este atributo, heredado de Dimension
		
		static size_t calcularTotal(const Array<T>&) const;
	public:
		//Constructores y destructor

		TensorGPU(const Array<T>&); //Le indicamos las dimensiones que usaremos

		TensorGPU(const Array<T>&, T); //Le indicamos ademas un valor para inicializar
		
		~TensorGPU(); //No es necesaria su implementacion, ya que las clases que usamos tienen bien definidos sus constructores. Se llaman a esos automaticamenteç
			      
		//Resto de metodos
		
		using Dimension::getNumDimensiones;
		using Dimension::getDimension;
		using Dimension::calcularTotal
		void fill(T); //Rellena el tensor ya inicializado


}

//Implementacion de metodos privados

//Devuelve el total de elementos que tendra el tensor
template <typename T>
size_t TensorGPU<T>::calcularTotal(const Array<T>& A) const{
	size_t total = 1;
	for(size_t i = 0; i < A.getSize(); i++) total *= A[i];
	return total;
}

//Constructores y destructor

template <typename T>
TensorGPU<T>::TensorGPU(const Array<T>& A): dimension(A), dato(calcularTotal(A)){} //Aqui aprovechamos los constructores de cada clase

template <typename T>
TensorGPU<T>::TensorGPU(const Array<T>& A, T valor): dimension(A), dato(calcularTotal(A), valor){}

template
