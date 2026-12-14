"""Load the isolated numeric variant without editing shared organization code."""
from pathlib import Path
import importlib.util,sys
def install():
    name='formation.numeric_td3'
    if name not in sys.modules:
        spec=importlib.util.spec_from_file_location(name,Path(__file__).with_name('numeric_td3.py'))
        module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module)
    module=sys.modules[name]
    import formation.training as training
    training.TD3=module.TD3
    return module
