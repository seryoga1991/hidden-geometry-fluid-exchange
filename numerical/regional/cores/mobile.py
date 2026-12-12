"""Fourier conventions for the fluid with a free mean velocity."""
from scipy import fft as dft
from particle import HERE
from solver import geometry,dot,curl,cross,project,resize,density,restart,AX
def rfft(z):return dft.rfftn(z,axes=AX,norm='forward',workers=2)

def irfft(z):return dft.irfftn(z,s=(z.shape[-2],)*3,axes=AX,norm='forward',workers=2)
