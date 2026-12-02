"""Equivalente a parameters.transmissionParameters.TransmissionParameters."""
import warnings
import numpy as np
from ..setting.cqi_parameter_type import CqiParameterType
from ..setting.layer_mapping_type import LayerMappingType
from ..setting.resource_grid import ResourceGrid as ResourceGridType
from ..setting.feedback_type import FeedbackType
from .layer_mapping import LayerMapping
from .cqi_parameters import CqiParameters
from .lte_cqi_parameters_ts36213_non_blc_eue1 import LteCqiParametersTS36213NonBLCEUE1
from .lte_cqi_parameters_ts36213_non_blc_eue2 import LteCqiParametersTS36213NonBLCEUE2
from .lte_cqi_parameters_ts36213_non_blc_eue4 import LteCqiParametersTS36213NonBLCEUE4

class TransmissionParameters:
    def __init__(self):
        self.bandwidthHz = 5e6
        self.cqiParameterType = CqiParameterType.Cqi64QAM
        self.layerMappingType = None
        self.resourceGridType = ResourceGridType.LTE
        self.feedbackType = None
        self.nCRCBits = 24
        self.fastBlerMapping = True
        self.mapperBlerThreshold = 0.1
        self.synchronizationSignalLTE = True
        self.referenceSignalLTE = True
        
        # Dependent properties
        self.redundancyVersion = [0, 1, 2, 3]
        self.cqiParameters = None
        self.blerCurves = None
        self.layerMapping = None
        self.resourceGrid = None

    @classmethod
    def get_downlink_transmission_parameters(cls) -> 'TransmissionParameters':
        obj = cls()
        obj.layerMappingType = LayerMappingType.DLLTE
        obj.feedbackType = FeedbackType.clsm
        return obj

    def set_dependent_parameters(self, params) -> None:
        # 1. Gerar CQI Parameters
        if self.cqiParameterType == CqiParameterType.Cqi64QAM:
            self.cqiParameters = LteCqiParametersTS36213NonBLCEUE1(self)
        elif self.cqiParameterType == CqiParameterType.Cqi256QAM:
            self.cqiParameters = LteCqiParametersTS36213NonBLCEUE2(self)
        elif self.cqiParameterType == CqiParameterType.Cqi1024QAM:
            self.cqiParameters = LteCqiParametersTS36213NonBLCEUE4(self)
        else:
            raise ValueError(f"'{self.cqiParameterType}' is an unknown type of cqi parameters!")
            
        # 2. BLER Curves (Stub temporário, pois precisa do pacote linkPerformanceModel)
        class BlerCurvesStub:
            def __init__(self): self.blerCurves = np.zeros((1, len(self.redundancyVersion)))
            def getSinr(self, bler, cqi, rv): return 0.0
        self.blerCurves = BlerCurvesStub()
        self.cqiParameters.setCqiMapperParameters(self.blerCurves)
        
        # 3. Layer Mapping
        self.layerMapping = LayerMapping.generate_layer_mapping(self.layerMappingType)
        
        # 4. Resource Grid (Stub temporário, pois precisamos da pasta +resourceGrid)
        class ResourceGridStub:
            nSymbolRBTot = 84
            nSubcarrierRb_base = 12
            referenceSymbolsPerRB = [4, 8, 12, 16, 20, 24, 28, 32]
            def generateResourceGrid(self, *args, **kwargs): pass
            def getNSynchronizationRb(self, bw): return np.zeros(100)
            def checkConfig(self, params): pass
        self.resourceGrid = ResourceGridStub()

    def check_parameters(self) -> None:
        if self.layerMapping is None or not isinstance(self.layerMapping, LayerMapping):
            raise ValueError('layerMapping must be a subclass of LayerMapping')

    def get_n_data_symbols(self, i_slot: int, i_rb_freq: list, n_tx: int) -> int:
        n_assigned_rbs = len(i_rb_freq)
        n_ref_sym = self.get_number_of_reference_symbols(n_tx, n_assigned_rbs)
        n_sync_sym = self.get_number_of_synchronization_symbols(i_slot, i_rb_freq)
        return self.resourceGrid.nSymbolRBTot * n_assigned_rbs - n_ref_sym - n_sync_sym

    def get_number_of_reference_symbols(self, n_tx: int, n_assigned_rbs: int) -> int:
        if self.referenceSignalLTE and n_tx <= 8:
            return self.resourceGrid.referenceSymbolsPerRB[n_tx - 1] * n_assigned_rbs
        return 0

    def get_number_of_synchronization_symbols(self, i_slot: int, i_rb_freq: list) -> int:
        if self.synchronizationSignalLTE and (i_slot - 1) % 5 == 0:
            n_sync_rb = self.resourceGrid.getNSynchronizationRb(self.bandwidthHz)
            return sum(n_sync_rb[i] for i in i_rb_freq) * self.resourceGrid.nSubcarrierRb_base
        return 0

    def get_tb_size_bits(self, i_slot: int, i_rb_freq: list, n_layer: int, n_tx: int, cqi) -> np.ndarray:
        n_data_symbols = self.get_n_data_symbols(i_slot, i_rb_freq, n_tx)
        cqi_arr = np.array(cqi)
        tb_size_bits = np.zeros(cqi_arr.shape)
        
        for i_cw in range(cqi_arr.shape[1] if cqi_arr.ndim > 1 else 1):
            eff = self.cqiParameters.getEfficiency(cqi_arr[:, i_cw] if cqi_arr.ndim > 1 else cqi_arr)
            tb_size_bits[:, i_cw] = np.maximum(8 * np.round(1/8 * n_data_symbols * eff) - self.nCRCBits, 0)
            
        layers_per_cw = self.layerMapping.get_n_layers_per_codeword(cqi_arr.shape[1] if cqi_arr.ndim > 1 else 1, n_layer)
        return tb_size_bits * layers_per_codeword(layers_per_cw)