"""Equivalente a precoders.PrecoderTechnology."""
from .precoder import Precoder

class PrecoderTechnology(Precoder):
    def __init__(self, tech_to_precoder_parameters):
        self.tech_to_precoder_mapping = tech_to_precoder_parameters

    def get_codebook(self, antennas):
        precoder_obj = self.tech_to_precoder_mapping[antennas[0].technology]
        return precoder_obj.get_codebook(antennas)

    def calculate_precoder(self, assigned_rbs, n_layer, antenna, feedback, i_antenna):
        precoder_obj = self.tech_to_precoder_mapping[antenna.technology]
        return precoder_obj.calculate_precoder(assigned_rbs, n_layer, antenna, feedback, i_antenna)

    @staticmethod
    def check_config(*args):
        return True