# HIFI - GAN V1 architecture notes...here we are going to write codes for converting mel spectrogram to neural vocoder

# Mel spectrogram config
n_mels =  80
hop_length = 256

#Generator config
upsample_rates = [8, 8, 2, 2]
upsample_initial_channel = 512


# Multi-receptive feild fusion
resblock_kernel_sizes = [3,7,11]

#Multi period discriminator
periods = [2,3,5,7,11]

# multi scale discriminator
number_of_scales = 3

# Calculate overall sampling factor
total_upsampling=1

for rate in upsample_rates:
    total_upsampling *= rate

print("HIFI-GAN ARCHOTECTURE")
print("_ _ _ _ _ _ _ _ _ _ ")
print("Mel bands:", n_mels)
print("Hop length:", hop_length)
print("Upsampling rates:", upsample_rates)
print("Total upsampling factor:", total_upsampling)
print("MRF kernel sizes:", resblock_kernel_sizes)
print("MPD periods:", periods)
print("MSD scales:", number_of_scales)

print("\nIs upsampling factor equal to hop length?")
print(total_upsampling == hop_length)