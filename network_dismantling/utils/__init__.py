"""Utils Module.

This module provides auxiliary tools and utility functions for the network 
dismantling framework, including performance optimization, process control, 
and data processing capabilities.

Core Functionality
------------------

**Early Stopping Mechanisms**
- Used for optimization algorithm convergence control
- Avoid unnecessary computational overhead
- Provide multiple stopping strategies

**Performance Optimization Tools**
- Algorithm execution monitoring
- Memory usage optimization
- Parallel computing support

**Data Processing Tools**
- Network data format conversion
- Result data organization and export
- Statistical information calculation

Available Components
--------------------

**Early Stoppers:**
- `SimpleEarlyStopper`: Simple early stopping based on iteration count
- Support for custom stopping conditions
- Can be combined with optimization algorithms (such as GDM, GND)

Usage Examples
--------------

```python
from network_dismantling.utils.early_stopper import SimpleEarlyStopper
from network_dismantling.node_selectors import GDM

# Create selector with early stopping mechanism
early_stopper = SimpleEarlyStopper(max_iterations=100, tolerance=1e-6)
gdm_selector = GDM(early_stopper=early_stopper)

# During dismantling process, algorithm will terminate early when stopping conditions are met
```

Design Principles
-----------------

1. **Modularity**: Each tool is independent and can be used separately
2. **Configurability**: Provide rich parameters to adapt to different needs  
3. **Lightweight**: Minimize dependencies to avoid affecting main framework performance
4. **Extensibility**: Easy to add new tools and functionality

Extension Guide
---------------

When adding new utility modules, it's recommended to follow these conventions:

```python
class NewUtilityTool:
    \"\"\"Brief description of the new tool\"\"\"
    
    def __init__(self, **kwargs):
        # Initialize parameters
        pass
    
    def process(self, data):
        # Main processing logic
        pass
    
    def reset(self):
        # Reset state (if needed)
        pass
```

Performance Considerations
-------------------------

- Utility modules should remain lightweight to avoid becoming performance bottlenecks
- For computationally intensive tools, consider providing parallelized versions
- Use caching mechanisms appropriately to avoid redundant calculations
- Provide progress callbacks and logging output where appropriate
"""

from .early_stopper import SimpleEarlyStopper

__all__ = ["SimpleEarlyStopper"]
