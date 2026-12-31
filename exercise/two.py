"""
Use an existing run with a visibly stretched box mesh. Pick one triangle touching a seam, then pick one of its edges whose vertex pair appears in *_orig_lens.pickle. Measure that same pair three ways:
Measurement	Where to get it
Flat fabric rest length	Look up the sorted pair of zero-based vertex IDs in *_orig_lens.pickle
Starting 3D length	Distance between those vertices in *_boxmesh.obj
Draped 3D length	Distance between the same vertices in *_sim.obj


OBJ face indices start at 1; the pickle keys start at 0. 
Pick the edge with the largest visible stretch so the difference is easy to see. 
Done when: you can explain, using your three numbers, why giving Warp only the starting OBJ would lose information. [
Where the flat lengths are saved (line 1316)](/Users/krishnumkhodke/Desktop/oss/GarmentCode/pygarment/meshgen/boxmeshgen.py:1316) · 
[Where `Cloth` uses them (line 124)](/Users/krishnumkhodke/Desktop/oss/GarmentCode/pygarment/meshgen/garment.py:124)
"""