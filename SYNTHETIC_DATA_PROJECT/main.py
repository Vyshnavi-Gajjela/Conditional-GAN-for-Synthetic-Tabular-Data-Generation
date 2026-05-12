
import os

print('\nTRAINING MODELS\n')

os.system('python src/train.py')

print('\nGENERATING SYNTHETIC DATA\n')

os.system('python src/generator.py')

print('\nEVALUATING MODELS\n')

os.system('python src/evaluation.py')

print('\nPRIVACY EVALUATION\n')

os.system('python src/privacy.py')
