/*Esta libreria implementa, partiendo de la libreria de array para gpu ya implementada, un tensor para la gpu (un array de n dimensiones)*/
#include <cstddef>
#include "ArrayGPU.cuh"
#include <cuda_realtime.h>

template <typename T>
struct TensorGPU{
	private:
		; //El puntero a la vram
		Array<size_t> dimension; //Array con las dimensiones del tensor
}
