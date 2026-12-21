from distributed_learning_simulation import AlgorithmRepository

from ...algorithm import FedNTKLoRAAlgorithm
from .server import FedNTKLoRAServer
from .worker import FedNTKLoRAWorker

AlgorithmRepository.register_algorithm(
    algorithm_name="FedNTK-LoRA",
    client_cls=FedNTKLoRAWorker,
    server_cls=FedNTKLoRAServer,
    algorithm_cls=FedNTKLoRAAlgorithm,
)
