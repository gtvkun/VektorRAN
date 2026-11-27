"""Equivalente a precoders.Precoder."""
from abc import ABC, abstractmethod
import numpy as np

class Precoder(ABC):
    @abstractmethod
    def calculate_precoder(self, assigned_rbs, n_layer, antenna, feedback, i_antenna):
        pass

    def get_precoder(self, assigned_rbs, n_layer, antenna, feedback, i_antenna):
        try:
            return self.calculate_precoder(assigned_rbs, n_layer, antenna, feedback, i_antenna)
        except Exception as e:
            print('\nCalculation of Precoder errored. Most likely this precoder class is not compatible to the selected FeedbackType.\n')
            raise e

    def get_das_antenna_precoder(self, antennas, i_antenna, bs_precoder):
        """Divide o precoder selecionado para a BS inteira no precoder específico da antena."""
        splitter = np.cumsum([ant.nTX for ant in antennas])
        
        lower = 0 if i_antenna == 1 else splitter[i_antenna - 2]
        upper = splitter[i_antenna - 1]
        
        return bs_precoder[lower:upper, :]