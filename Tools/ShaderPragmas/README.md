# Shader compiler pragmas

`shader_pragmas.py` sets two pragmas in all `.compute` and `.shader` files of the package:

| Pragma | Effect | Default in the repository |
|---|---|---|
| `#pragma use_dxc d3d12` | Unity compiles the shader with DXC on D3D12. | On |
| `#pragma enable_d3d11_debug_symbols` | Unity adds debug symbols and disables optimizations. | Off |

Run the script from the root of the repository. You must have Python 3.

```
python Tools/ShaderPragmas/shader_pragmas.py                 # show the current state
python Tools/ShaderPragmas/shader_pragmas.py --debug on      # add debug symbols, for profiling or shader debugging
python Tools/ShaderPragmas/shader_pragmas.py --debug off
python Tools/ShaderPragmas/shader_pragmas.py --dxc off       # use the compiler of the build profile again
python Tools/ShaderPragmas/shader_pragmas.py --dxc on
```

A pragma that you do not name on the command line does not change.

## Notes

- Set debug symbols to off before you measure performance or commit. The shaders are slower when it is on.
- DXC does not work with D3D11. With D3D11, `use_dxc d3d12` has no effect.
- To use DXC on other graphics APIs, use `--apis`, for example `--dxc on --apis d3d12,vulkan`. `--apis all` writes `use_dxc` with no list. Unity calls DXC on Vulkan and Metal experimental.
- The script replaces each line that has one of these two pragmas, also a line that you wrote by hand.
- The script changes the files. Unity then imports the shaders again.
