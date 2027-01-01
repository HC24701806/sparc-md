This archive contains the parameters for the molecular dynamics found in the ATLAS database (https://www.dsimb.inserm.fr/ATLAS).

ATLAS gathers standardized molecular dynamics simulations of protein structures accompanied by their analysis in the form of interactive diagrams and trajectory visualization. All the raw trajectories as well as the results of analysis are available for download.


 • ARCHIVE CONTENT •
     - 1_minimization.mdp: GROMACS minimization molecular dynamics parameters.
     - 2.1_equilibration.mdp: GROMACS NVT equilibration molecular dynamics parameters.
     - 2.2_equilibration.mdp: GROMACS NPT equilibration molecular dynamics parameters.
     - 3_production.mdp: GROMACS NPT production molecular dynamics parameters.
     - charmm36m.ff: Folder containing the CHARMM36m force-field.


 • PROTEIN STRUCTURES IN ATLAS •
High-quality protein chains from the PDB were thoroughly filtered to remove structural redundancy in terms of X-class ECOD domains (possible homology). These chains have a length ⩾ 38 residues and a resolution ⩽ 2 Å in X-ray crystallography.
After downloading and cleaning this selection of PDB files by removing all non-standard amino acids (HETATM lines), water molecules and ligands, the missing atoms in incomplete side chains were corrected using MODELLER v10.1. Then, all the proteins without an ECOD ID (v285) and the membrane proteins (union of OPM, PDBTM, MemProtMD and mpstruc from the RCSB PDB) were filtered out. Proteins with alignment ambiguities between the reference sequence and the experimentally resolved residues were also excluded from the dataset to avoid incorrect missing residues reconstruction.
	
We then selected the best chain of each ECOD X-class domain. To do so, proteins with more than 10 consecutive gaps were excluded from the dataset. In the remaining proteins, we prioritized the ones part of the quality-filtered rotamers datasets Top8000 and Top2018, as they are robust molecular dynamics starting points to obtain relevant protein motion. In addition, we prioritized proteins crystalised in monomeric state by selecting first monomeric structures predicted by PISA as monomeric, then monomeric structures predicted as multimeric by PISA and finally multimeric structures to still include domains only resolved in high-quality as complexes. At last, all ex-aequo were ranked by quality determined by: i) low number of consecutive gaps; ii) maximal sequence length; iii) and low proportion of gaps in the protein.
Finally, we have modeled missing residues for the selected protein structures using Modeller v10.1 for proteins containing no more than 5 consecutive gaps, and AlphaFold v2.1.0 for proteins containing between 5 and 10 consecutive gaps in their resolved structure. We choose these thresholds in order to maximize the reliability of the models in a reasonable computation time.


 • MOLECULAR DYNAMICS SIMULATION OF PROTEINS IN ATLAS •
Every protein chain of the ATLAS database was simulated with 3 all-atom molecular dynamics replicates, using GROMACS and the CHARMM36m force field. Each replicate was performed in a water solution (TIP3P) under room temperature (300K) for 100 ns, using a triclinic box and Na+/Cl- ions at a concentration of 150 mM.

Detailed molecular dynamics protocol:
All-atom molecular dynamics (MD) simulations were performed with GROMACS v2019.6 with the CHARMM36m force field (version of July 2020). Each protein was solvated in a periodic triclinic box using TIP3P water molecules and neutralized with Na+/Cl- ions at a concentration of 150 mM.
To optimize system geometry before the simulation, the energy of the system was minimized using the steepest descent algorithm for 5000 steps. Next, the system was first equilibrated for 200 ps in a canonical ensemble (NVT) with a 1 fs time step, and then for 1 ns in a isotherm-isobar thermodynamics ensemble (NPT) with a 2 fs time step, using the leap-frog integrator. The temperature was stabilized at 300 K using Nosé-Hoover thermostat with corrections every 1 ps (𝜏T) for both NVT and NPT ensemble. During NPT equilibration the pressure was maintained at 1 bar using the isotropic Parrinello-Rahman barostat with 𝜏p equal 5 ps. During the minimisation and equilibration steps, the position of heavy atoms were constrained and covalent bonds involving hydrogen atoms were constrained using the LINCS algorithm. Long-range electrostatic interactions are handled with the Particle-Mesh Ewald (PME) method. Finally, we released the heavy atoms constraints for the NPT production step, using the same parameters as the NPT equilibration step. The final production MD simulations were performed in 3 replicates of 100 ns each with a time step of 2 fs, while saving atomic coordinates every 10 ps.


 • LICENSE •
The ATLAS database is released under a Creative Commons Attribution-NonCommercial 4.0 International license (CC-BY-NC). This license is one of the Creative Commons licenses and allows users to share and adapt the dataset if they give credit to the copyright holder and do not use the dataset for any commercial purposes. See https://creativecommons.org/licenses/by-nc/4.0/ for details.
Please contact us for commercial use.


 • CONTACTS •
For scientific collaboration, please contact:
      Tatiana GALOCHKINA, Associate Professor, Université Paris Cité
      tatiana.galochkina (at) u-paris.fr
  or
      Jean-Christophe GELLY, Professor, Université Paris Cité
      jean-christophe.gelly (at) u-paris.fr

