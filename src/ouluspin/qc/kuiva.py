# SPDX-FileCopyrightText: 2020-2026 Akseli Mansikkamäki
# SPDX-License-Identifier: GPL-3.0-or-later

import sys
import json

import numpy as np

from ouluspin import pseudospin_mapping


class KuivaPseudospinFile:
    """A class to read the pseudospin mapping data (.psd) written by a Kuiva
    calculation.

    Kuiva does not map its states onto pseudospins: it writes the
    information the mapping needs and leaves the mapping to
    PseudoSpinMapping. The file carries

      - the ab initio states of the manifold: their energies (the
        Hamiltonian is diagonal) and the three Cartesian components of the
        magnetic moment over them;
      - the site factorization: the matrix F[i,p] = <i|p> expressing the
        states over the product of the local multiplet spaces of the
        magnetic sites (site 0 slowest, the ordering of PseudoSpinBasis),
        each local space in an arbitrary orthonormal basis that is NOT
        labelled by M, and in that local basis the local moment of every
        site;
      - where the Kuiva route builds it, the time-reversal operator
        Theta = theta K of the manifold and of every site (K the complex
        conjugation in the stored basis);
      - the measured precision of the moment matrices (the deviation of the
        moment from time-oddness), the gap from the manifold to the next
        state of the calculation, and the provenance of the Hamiltonian.

    The site_factorization method returns the factorization as an instance
    of SiteFactorization, ready to be given to PseudoSpinMapping, and the
    ElectronExchangeSystem.from_kuiva_data class method does all of this in
    one call.

    The factorization comes in two kinds, recorded in the header: 'exact'
    (Kuiva's tensor-network route, whose model space IS the product of the
    site spaces, so that F is unitary) and 'approximate' (Kuiva's CI route,
    where F is the overlap of the states with the product of the site
    spaces, its norm reduced by the charge-transfer and excited-multiplet
    admixtures; the weight |F|^2/N is recorded).

    The conventions of the file are the following.
      - The energies are stored in hartree and are converted to the energy
        unit of the unit system on reading; they exclude the energy shift
        (the inactive-core energy) recorded in the header.
      - The magnetic moment matrices are stored in units of the Bohr
        magneton, and the Bohr magneton of the unit system is multiplied in
        on request.
      - The phases of the states and the local bases of the sites are
        arbitrary: nothing is canonicalized.

    Arguments
    ---------
    filename : str
        Name of the Kuiva pseudospin file.
    units : EnergyUnitSystem
        The energy unit system.

    Attributes
    ----------
    filename : str
        Name of the Kuiva pseudospin file.
    units : EnergyUnitSystem
        The energy unit system.
    version : int
        Format version of the file.
    header : dict
        The whole header of the file as it was read, the keywords as keys
        and the rest of each line as a string value.
    route : str
        The route of the Kuiva calculation, 'ci' or 'network'.
    n_sites : int
        The number of magnetic sites.
    n_states : int
        The number of states of the manifold, i.e. the dimension of every
        matrix over the states.
    dimension_list : list of int
        The dimensions of the local multiplet spaces of the sites.
    pseudospin_list : list of int
        The pseudospins the local spaces correspond to, 2S = d - 1, as
        multiples of two, in the order of the sites.
    site_list : list of dict
        The data of each site, with the keys 'index', 'dim', 'n_electrons'
        (int or None), 'kramers' (boolean or None), 'population', 'gap_ratio',
        'charge_purity', 'label' and 'orbitals' (tuple of int).
    factorization_exact : boolean
        Whether the factorization is exact by construction.
    factorization_weight : float
        The fraction of the manifold inside the product of the site spaces.
    has_time_reversal : boolean
        Whether the file carries the time-reversal operator.
    moment_precision : float or None
        The measured relative precision of the moment matrices, or None.
    boundary_gap_cm : float or None
        The gap in cm^-1 from the highest state of the manifold to the next
        state of the Kuiva calculation, or None when none was solved.
    energy_shift : float
        The energy shift (the inactive-core energy) that is NOT included in
        the stored energies, in hartree as it was read.
    provenance : dict
        The provenance block of the file.

    Public methods
    --------------
    hamiltonian(subtract_ground_energy=True) : array of complex128
        The Hamiltonian over the states: a diagonal matrix of the energies.
    energies(include_shift=False) : array of float64
        The energies of the states in ascending order.
    relative_energies() : array of float64
        The energies relative to the lowest one.
    magnetic_moment(include_bohr_magneton=True) : list of array of complex128
        The three Cartesian components of the magnetic moment over the
        states.
    factorization() : array of complex128
        The matrix F[i,p] = <i|p>.
    site_moment(site,include_bohr_magneton=True) : list of array of complex128
        The local moment of a site in its local basis.
    site_time_reversal(site) : array of complex128 or None
        The unitary part of the time reversal of a site in its local basis.
    time_reversal_matrix() : array of complex128 or None
        The unitary part theta of the time reversal over the states.
    site_factorization(include_bohr_magneton=True) : SiteFactorization
        The factorization, the local moments, the local time reversals, the
        labels and the electron counts as an instance of SiteFactorization.

    Class methods
    -------------
    run_tests(print_output=True) : boolean
        Initiate the class using a synthetic pseudospin file and run a set
        of internal tests. Return True if all tests passed.

    Private methods
    ---------------
    __error(message)
        Report an error and stop.
    __warning(message)
        Report a warning and continue.
    __parse()
        Parse the whole file once and store the contents of its sections.
    __check_matrices()
        Check the internal consistency of the matrices of the file.
    """

    def __error(self, message):
        """Report an error and stop. The message is printed one line at a
        time, so that every line of a message of several lines is marked as
        an error, and the header names the class of the instance, so that an
        error raised in a base class points at the class that was built.
        """
        print("ERROR in " + type(self).__name__ + ".")
        for line in message.split("\n"):
            print("ERROR: " + line)
        print("Error termination.")
        sys.exit(1)


    def __warning(self, message):
        """Report a warning and continue. The message is printed the way the
        one of __error is, and the calculation goes on.
        """
        print("WARNING in " + type(self).__name__ + ".")
        for line in message.split("\n"):
            print("Warning: " + line)
        print()


    def __parse(self):
        """Parse the whole file once and store the contents of its sections
        as attributes.

        The format is line oriented: lines starting with a hash are
        comments, the sections are opened by a [SECTION] marker and closed
        by an [END] marker, and the elements of the matrices are given one
        per line as the record 'i j Re Im'.
        """
        header = {}
        provenance_lines = []
        site_list = []
        energy_list = []
        matrix_dict = {}
        site_matrix_dict = {}

        section = None
        key = None
        current_matrix = None

        f = open(self.filename)

        for raw_line in f:
            line = raw_line.rstrip()

            if line.strip() == '' or line.lstrip().startswith('#'):
                continue

            if line.lstrip().startswith('['):
                tag = line.strip()[1:-1]

                if tag == 'END':
                    if section == 'PROVENANCE':
                        try:
                            self.provenance = json.loads("\n".join(provenance_lines))
                        except json.JSONDecodeError:
                            self.__error("The [PROVENANCE] section of the file "
                                         + self.filename + "\ndoes not contain valid JSON.")
                    section = None
                    key = None
                    current_matrix = None
                    continue

                field_list = tag.split()
                section = field_list[0]

                if section == 'MATRIX':
                    key = field_list[1]
                elif section == 'SITE_MATRIX':
                    key = (int(field_list[1]),field_list[2])

                continue

            if section == 'HEADER':
                keyword, _, value = line.strip().partition(' ')
                header[keyword] = value.strip()

            elif section == 'PROVENANCE':
                provenance_lines.append(line)

            elif section == 'SITES':
                # Three groups separated by vertical bars: the numbers of
                # the site, its label and its orbitals.
                head, label, orbitals = [part.strip() for part in line.split('|')]
                field_list = head.split()
                site_list.append({
                    'index': int(field_list[0]),
                    'dim': int(field_list[1]),
                    'n_electrons': None if field_list[2] == '?' else int(field_list[2]),
                    'kramers': None if field_list[3] == '?' else field_list[3] == 'yes',
                    'population': float(field_list[4]),
                    'gap_ratio': float(field_list[5]),
                    'charge_purity': float(field_list[6]),
                    'label': '' if label == '-' else label,
                    'orbitals': tuple(int(x) for x in orbitals.split())})

            elif section == 'ENERGIES':
                energy_list.append(float(line.split()[1]))

            elif section == 'MATRIX' or section == 'SITE_MATRIX':
                field_list = line.split()

                if field_list[0] == 'shape':
                    current_matrix = np.zeros((int(field_list[1]),int(field_list[2])),
                                              dtype=np.complex128)
                    if section == 'MATRIX':
                        matrix_dict[key] = current_matrix
                    else:
                        site_matrix_dict[key] = current_matrix

                elif field_list[0] == 'unit':
                    continue

                elif current_matrix is None:
                    self.__error("An element record precedes the shape line of the matrix "
                                 + str(key) + "\nin the file " + self.filename
                                 + "; the file is malformed.")

                else:
                    current_matrix[int(field_list[0])][int(field_list[1])] = \
                        complex(float(field_list[2]),float(field_list[3]))

        f.close()

        # The format and its version are checked before anything else is
        # read from the header, so that a file of an unknown version is
        # refused rather than misinterpreted.
        if not header.get('format','') == 'KUIVA_PSEUDOSPIN':
            self.__error("The file " + self.filename + " does not declare the\n"
                         "KUIVA_PSEUDOSPIN format.")

        try:
            self.version = int(header.get('format_version','-1'))
        except ValueError:
            self.version = -1

        allowed_versions = [2]
        if not self.version in allowed_versions:
            self.__error("Unsupported version of the KUIVA_PSEUDOSPIN format: "
                         + header.get('format_version','none') + ".\n"
                         "This reader knows the versions " + str(allowed_versions)
                         + " and refuses to guess. A file of version 1 (a\npseudospin basis "
                         "labelled by Kuiva) must be regenerated with a current\nKuiva.")

        for keyword in ('n_sites','n_states','route','factorization'):
            if not keyword in header:
                self.__error("The header of the file " + self.filename
                             + " does not\ncontain the keyword " + keyword + ".")

        if not header.get('energy_unit','Eh') == 'Eh':
            self.__error("The file " + self.filename + " stores its energies in the\n"
                         "unit " + header['energy_unit'] + "; this reader expects hartree (Eh).")
        if not header.get('moment_unit','mu_B') == 'mu_B':
            self.__error("The file " + self.filename + " stores its magnetic moments in\n"
                         "the unit " + header['moment_unit'] + "; this reader expects Bohr "
                         "magnetons (mu_B).")

        self.header = header
        self.route = header['route']
        self.n_sites = int(header['n_sites'])
        self.n_states = int(header['n_states'])
        self.energy_shift = float(header.get('energy_shift','0.0'))
        self.factorization_exact = header['factorization'] == 'exact'
        self.factorization_weight = float(header.get('factorization_weight','nan'))
        self.phase_convention = header.get('phase_convention','')

        def optional_float(keyword):
            value = header.get(keyword,'none')
            return None if value == 'none' else float(value)

        self.moment_precision = optional_float('moment_precision')
        self.boundary_gap_cm = optional_float('boundary_gap_cm')

        self.site_list = site_list
        self.dimension_list = [site['dim'] for site in site_list]
        self.pseudospin_list = [site['dim'] - 1 for site in site_list]

        self.__energy_array = np.array(energy_list, dtype=np.float64)
        self.__matrix_dict = matrix_dict
        self.__site_matrix_dict = site_matrix_dict
        self.has_time_reversal = 'theta' in matrix_dict

        # The dimensions of everything that was read are checked against
        # the header, so that a truncated or inconsistent file is caught
        # here rather than in the middle of an analysis.
        if not len(site_list) == self.n_sites:
            self.__error("The [SITES] section of the file " + self.filename + " lists "
                         + str(len(site_list)) + " sites\nbut the header declares "
                         + str(self.n_sites) + ".")
        if not int(np.prod(self.dimension_list)) == self.n_states:
            self.__error("The product of the dimensions of the sites of the file\n"
                         + self.filename + " is " + str(int(np.prod(self.dimension_list)))
                         + " but the header declares " + str(self.n_states) + " states.")
        if not self.__energy_array.shape[0] == self.n_states:
            self.__error("The [ENERGIES] section of the file " + self.filename + " lists "
                         + str(self.__energy_array.shape[0]) + "\nenergies but the header "
                         "declares " + str(self.n_states) + " states.")

        for tag in ('H','mu_x','mu_y','mu_z','F'):
            if not tag in matrix_dict:
                self.__error("The matrix " + tag + " was not found in the file "
                             + self.filename + ".")
        for tag in ('H','mu_x','mu_y','mu_z','F','theta'):
            if tag in matrix_dict and not matrix_dict[tag].shape == (self.n_states,self.n_states):
                self.__error("The matrix " + tag + " of the file " + self.filename
                             + " has the dimensions\n" + str(matrix_dict[tag].shape)
                             + " instead of " + str((self.n_states,self.n_states)) + ".")

        for site in range(0,self.n_sites):
            for tag in ('mu_x','mu_y','mu_z'):
                if not (site,tag) in site_matrix_dict:
                    self.__error("The file " + self.filename + " does not contain the local "
                                 "moment\n" + tag + " of site " + str(site) + ".")
        for site, tag in iter(site_matrix_dict):
            if site < 0 or site >= self.n_sites:
                self.__error("The file " + self.filename + " contains the matrix " + tag
                             + " of site\n" + str(site) + " but the file has only "
                             + str(self.n_sites) + " sites.")
            dim = site_list[site]['dim']
            if not site_matrix_dict[(site,tag)].shape == (dim,dim):
                self.__error("The matrix " + tag + " of site " + str(site) + " of the file\n"
                             + self.filename + " has the dimensions "
                             + str(site_matrix_dict[(site,tag)].shape)
                             + " instead of " + str((dim,dim)) + ".")


    def __check_matrices(self):
        """Check the internal consistency of the matrices of the file: the
        Hamiltonian is diagonal with the listed energies, the moment is
        Hermitean and the time-reversal matrix unitary. An inconsistency is
        reported as a warning, as the matrices can still be analyzed.
        """
        H = self.__matrix_dict['H']
        if not np.allclose(H,np.diag(np.diag(H))) \
           or not np.allclose(np.real(np.diag(H)),self.__energy_array):
            self.__warning("The Hamiltonian of the file " + self.filename + " is not the\n"
                           "diagonal matrix of the listed energies, which the format requires.")

        for tag in ('mu_x','mu_y','mu_z'):
            matrix = self.__matrix_dict[tag]
            if not np.allclose(matrix,matrix.conj().T):
                self.__warning("The matrix " + tag + " of the file " + self.filename
                               + " is not Hermitean.")

        if self.has_time_reversal:
            theta = self.__matrix_dict['theta']
            if not np.allclose(theta.conj().T @ theta,np.identity(self.n_states)):
                self.__warning("The time-reversal matrix of the file " + self.filename
                               + "\nis not unitary.")

        if np.any(np.diff(self.__energy_array) < 0.0):
            self.__warning("The energies of the file " + self.filename + " are not listed "
                           "in\nascending order, which the format expects.")


    def hamiltonian(self, subtract_ground_energy=True):
        """The Hamiltonian over the states, i.e. the diagonal matrix of their
        energies, in the current energy unit.

        Optional arguments
        ------------------
        subtract_ground_energy : boolean
            Whether the energy of the ground state is subtracted, so that the
            ground state lies at zero, which is the form the rest of the
            library works with. Default is True.
        """
        values = self.__energy_array.copy()
        if subtract_ground_energy:
            values = values - np.min(values)

        return self.units.convert_energy_unit(np.diag(values).astype(np.complex128),'hartree')


    def energies(self, include_shift=False):
        """The energies of the states in ascending order, in the current
        energy unit.

        Optional arguments
        ------------------
        include_shift : boolean
            Whether the energy shift of the file is added, i.e. whether total
            energies are returned. Default is False.
        """
        value_array = self.__energy_array.copy()
        if include_shift:
            value_array = value_array + self.energy_shift

        return self.units.convert_energy_unit(value_array,'hartree')


    def relative_energies(self):
        """The energies of the states relative to the lowest one, in the
        current energy unit.
        """
        return self.units.convert_energy_unit(self.__energy_array - np.min(self.__energy_array),
                                              'hartree')


    def magnetic_moment(self, include_bohr_magneton=True):
        """A list of the matrices of the three Cartesian components of the
        magnetic moment over the states. The optional argument sets whether
        the Bohr magneton is included in the matrices.
        """
        factor = self.units.mu_B if include_bohr_magneton else 1.0

        return [factor*np.array(self.__matrix_dict[tag], dtype=np.complex128)
                for tag in ('mu_x','mu_y','mu_z')]


    def factorization(self):
        """The factorization F[i,p] = <i|p> of the states over the product of
        the local spaces of the sites (site 0 slowest).
        """
        return np.array(self.__matrix_dict['F'], dtype=np.complex128)


    def site_moment(self, site, include_bohr_magneton=True):
        """A list of the matrices of the three Cartesian components of the
        local magnetic moment of a site, in the arbitrary local basis of the
        site that the factorization is written in.

        Arguments
        ---------
        site : int
            The index of the site.

        Optional arguments
        ------------------
        include_bohr_magneton : boolean
            Whether the Bohr magneton is included. Default is True.
        """
        if site < 0 or site >= self.n_sites:
            self.__error("The site " + str(site) + " was requested of the file "
                         + self.filename + ",\nwhich has " + str(self.n_sites) + " sites.")
        factor = self.units.mu_B if include_bohr_magneton else 1.0

        return [factor*np.array(self.__site_matrix_dict[(int(site),tag)], dtype=np.complex128)
                for tag in ('mu_x','mu_y','mu_z')]


    def site_time_reversal(self, site):
        """The unitary part theta_A of the time reversal of a site in its
        local basis, or None when the file does not carry it.

        Arguments
        ---------
        site : int
            The index of the site.
        """
        matrix = self.__site_matrix_dict.get((int(site),'theta'))
        return None if matrix is None else np.array(matrix, dtype=np.complex128)


    def time_reversal_matrix(self):
        """The unitary part theta of the time-reversal operator over the
        states, Theta = theta K, or None when the file does not carry it.
        """
        if not self.has_time_reversal:
            return None
        return np.array(self.__matrix_dict['theta'], dtype=np.complex128)


    def site_factorization(self, include_bohr_magneton=True):
        """The site factorization of the file as an instance of
        SiteFactorization, with the local moments (in the unit set by the
        optional argument, which must match the unit of the moment matrices
        given to the mapping), the local time reversals, the labels and the
        electron counts of the sites.

        Optional arguments
        ------------------
        include_bohr_magneton : boolean
            Whether the Bohr magneton is included in the local moments.
            Default is True.
        """
        thetas = [self.site_time_reversal(A) for A in range(0,self.n_sites)]

        return pseudospin_mapping.SiteFactorization(
            self.factorization(),self.dimension_list,
            site_moment_matrix_list=[self.site_moment(A,include_bohr_magneton)
                                     for A in range(0,self.n_sites)],
            site_time_reversal_list=None if all(t is None for t in thetas) else thetas,
            label_list=[site['label'] or "site " + str(site['index']) for site in self.site_list],
            electron_count_list=[site['n_electrons'] for site in self.site_list],
            exact=self.factorization_exact)


    def __repr__(self):
        """Return some basic info on the file."""
        tmp_str = ""
        tmp_str += "KUIVA PSEUDOSPIN MAPPING DATA\n\n"
        tmp_str += "  File name:            " + self.filename + "\n"
        tmp_str += "  File format version:  " + str(self.version) + "\n"
        tmp_str += "  Kuiva route:          " + self.route + "\n"
        tmp_str += "  Number of sites:      " + str(self.n_sites) + "\n"
        tmp_str += "  Site dimensions:      " + str(self.dimension_list) + "\n"
        tmp_str += "  Number of states:     " + str(self.n_states) + "\n"
        tmp_str += "  Factorization:        " + ("exact" if self.factorization_exact
                                                 else "approximate") \
                   + ", weight {0:.8f}\n".format(self.factorization_weight)
        tmp_str += "  Time reversal:        " + ("included" if self.has_time_reversal
                                                 else "not included") + "\n\n"

        return tmp_str


    def __init__(self, filename, units):
        """Upon class initiation, check that the file exists, parse it whole
        and check the consistency of its matrices.
        """
        self.filename = filename
        self.units    = units

        try:
            f = open(self.filename)
        except FileNotFoundError:
            self.__error("file " + self.filename + " not found.")
        else:
            f.close()

        self.provenance = {}

        self.__parse()
        self.__check_matrices()

        if not self.provenance:
            self.__warning("The file " + self.filename + " carries no provenance of the\n"
                           "Hamiltonian; the screening and decoupling records of the Kuiva\n"
                           "calculation are normally present.")


    @classmethod
    def run_tests(cls, print_output=True):
        """Initiate the class using a synthetic pseudospin file and run a
        set of tests on the class constructor and the reading methods.
        Return True if all tests passed and False otherwise.

        The synthetic file describes two Kramers sites with the moments
        -g S of known g tensors, factorized exactly in random local bases,
        with the time-reversal operators that belong to them, so that the
        file can be checked against the model it was built from and the
        mapping of the file recovers the model.

        Optional arguments
        ------------------
        print_output : boolean
            Whether to print the outcome of each test. Default is True.
        """
        import os
        import tempfile

        from ouluspin import _debug as debug_output
        from ouluspin import units as units_module

        result_list = []
        def check(test_name,condition):
            result_list.append(debug_output.test_check('KuivaPseudospinFile',
                                                       test_name,condition,print_output))

        tmp_units = units_module.EnergyUnitSystem('wavenumber')
        hartree = tmp_units.convert_energy_unit(1.0,'hartree')

        rng = np.random.default_rng(7)
        def random_unitary(n):
            Z = rng.standard_normal((n,n)) + 1j*rng.standard_normal((n,n))
            Q, R = np.linalg.qr(Z)
            return Q*(np.diag(R)/np.abs(np.diag(R)))

        S = debug_output.spin_matrices(1)
        theta_half = np.array([[0.0,-1.0],[1.0,0.0]], dtype=np.complex128)
        g_list = [np.diag([2.0,2.1,8.0]),np.diag([1.9,2.0,2.2])]
        I2 = np.identity(2)
        site_ops = [[np.kron(s,I2) for s in S],[np.kron(I2,s) for s in S]]
        mu_product = [-sum(g_list[i][a][b]*site_ops[i][b] for i in range(0,2) for b in range(0,3))
                      for a in range(0,3)]
        H_product = 1.0e-4*sum(site_ops[0][a] @ site_ops[1][a] for a in range(0,3)) \
                    + 2.0e-5*site_ops[0][2]
        energies, states = np.linalg.eigh(H_product)

        # The local bases are arbitrary: random local unitaries V_A.
        V_list = [random_unitary(2),random_unitary(2)]
        V = np.kron(V_list[0],V_list[1])
        F = states.conj().T @ V                     # <state i | local product p>
        mu_states = [states.conj().T @ m @ states for m in mu_product]
        site_mu = [[V_A.conj().T @ (-sum(g_list[i][a][b]*S[b] for b in range(0,3))) @ V_A
                    for a in range(0,3)] for i, V_A in enumerate(V_list)]
        site_theta = [V_A.conj().T @ theta_half @ np.conj(V_A) for V_A in V_list]
        theta_states = states.conj().T @ np.kron(theta_half,theta_half) @ np.conj(states)

        def matrix_block(tag,matrix,unit="1"):
            block_str  = "[" + tag + "]\n"
            block_str += "shape      {0} {1}\n".format(matrix.shape[0],matrix.shape[1])
            block_str += "unit       " + unit + "\n"
            for i in range(0,matrix.shape[0]):
                for j in range(0,matrix.shape[1]):
                    block_str += "{0:6d} {1:6d}  {2:+.16e} {3:+.16e}\n".format(
                        i,j,matrix[i][j].real,matrix[i][j].imag)
            block_str += "[END]\n\n"
            return block_str

        energies = energies - 1.0
        content  = "# A synthetic Kuiva pseudospin file.\n"
        content += "[HEADER]\n"
        for keyword, value in (('format','KUIVA_PSEUDOSPIN'),('format_version','2'),
                               ('route','ci'),('n_sites','2'),('n_states','4'),
                               ('energy_unit','Eh'),('moment_unit','mu_B'),
                               ('energy_shift','+1.5000000000000000e+00'),
                               ('hamiltonian_is_diagonal','yes'),
                               ('factorization','approximate'),
                               ('factorization_weight','1.0000000000000000e+00'),
                               ('time_reversal','included'),
                               ('moment_precision','3.000000e-12'),
                               ('boundary_gap_cm','2.50000000e+02'),
                               ('phase_convention','arbitrary (not canonicalized)')):
            content += "{0:32s} {1}\n".format(keyword,value)
        content += "[END]\n\n"
        content += "[PROVENANCE]\n{\"code\": \"kuiva\", \"system\": \"synthetic\"}\n[END]\n\n"
        content += "[SITES]\n"
        content += "    0    2    1  yes 9.9e-01 inf 1.0e+00 | Dy1 | 0 1 2 3\n"
        content += "    1    2    1  yes 9.8e-01 4.0e+01 1.0e+00 | Dy2 | 4 5 6 7\n"
        content += "[END]\n\n"
        content += "[ENERGIES]\n"
        for i, value in enumerate(energies):
            content += "{0:6d}  {1:+.16e}  {2:+.8e}\n".format(i,value,(value - energies[0])*hartree)
        content += "[END]\n\n"
        content += matrix_block('MATRIX H',np.diag(energies).astype(np.complex128),"Eh")
        for a, tag in enumerate(('mu_x','mu_y','mu_z')):
            content += matrix_block('MATRIX ' + tag,mu_states[a],"mu_B")
        content += matrix_block('MATRIX F',F)
        content += matrix_block('MATRIX theta',theta_states)
        for site in range(0,2):
            for a, tag in enumerate(('mu_x','mu_y','mu_z')):
                content += matrix_block('SITE_MATRIX ' + str(site) + ' ' + tag,site_mu[site][a],"mu_B")
            content += matrix_block('SITE_MATRIX ' + str(site) + ' theta',site_theta[site])

        with tempfile.TemporaryDirectory() as tmp_dir:
            filename = os.path.join(tmp_dir,'model.psd')
            with open(filename,'w') as f:
                f.write(content)

            calculation = cls(filename,tmp_units)

            check('format version read', calculation.version == 2)
            check('header read',
                  calculation.n_sites == 2 and calculation.n_states == 4
                  and calculation.route == 'ci' and not calculation.factorization_exact
                  and calculation.has_time_reversal)
            check('precision and boundary gap read',
                  abs(calculation.moment_precision - 3.0e-12) < 1.0e-20
                  and abs(calculation.boundary_gap_cm - 250.0) < 1.0e-8)
            check('sites read',
                  calculation.dimension_list == [2,2] and calculation.pseudospin_list == [1,1]
                  and calculation.site_list[1]['label'] == 'Dy2'
                  and calculation.site_list[0]['kramers'] is True
                  and calculation.site_list[1]['orbitals'] == (4,5,6,7)
                  and np.isinf(calculation.site_list[0]['gap_ratio']))
            check('provenance read', calculation.provenance['code'] == 'kuiva')
            check('Hamiltonian is the diagonal of the energies, ground state at zero',
                  np.allclose(calculation.hamiltonian(),
                              hartree*np.diag(energies - energies[0])))
            check('energy shift added on request',
                  np.allclose(calculation.energies(include_shift=True) - calculation.energies(),
                              hartree*1.5))
            check('moment read and Bohr magneton included on request',
                  np.allclose(calculation.magnetic_moment(include_bohr_magneton=False)[2],
                              mu_states[2])
                  and np.allclose(calculation.magnetic_moment()[0],tmp_units.mu_B*mu_states[0]))
            check('factorization and time reversal read',
                  np.allclose(calculation.factorization(),F)
                  and np.allclose(calculation.time_reversal_matrix(),theta_states))
            check('local moments and time reversals read',
                  np.allclose(calculation.site_moment(1,include_bohr_magneton=False)[2],site_mu[1][2])
                  and np.allclose(calculation.site_time_reversal(0),site_theta[0]))

            factorization = calculation.site_factorization(include_bohr_magneton=False)
            check('site factorization built',
                  isinstance(factorization,pseudospin_mapping.SiteFactorization)
                  and factorization.kramers_site_list == [True,True]
                  and factorization.label_list == ['Dy1','Dy2']
                  and abs(factorization.weight - 1.0) < 1.0e-12)

            # The mapping of the file recovers the g tensors of the model on
            # the right sites, in the order of the file.
            mapping = pseudospin_mapping.PseudoSpinMapping(
                calculation.magnetic_moment(include_bohr_magneton=False),
                site_factorization=factorization,
                time_reversal_matrix=calculation.time_reversal_matrix(),n_starts=4)
            check('mapping of the file recovers the sites',
                  np.allclose(mapping.principal_g_value_list[0],[2.0,2.1,8.0],atol=1.0e-8)
                  and np.allclose(mapping.principal_g_value_list[1],[1.9,2.0,2.2],atol=1.0e-8))
            check('mapping of the file has standard time reversal',
                  mapping.time_reversal_operator_deviation < 1.0e-8)
            check('string representation of the file rendered', len(str(calculation)) > 0)

        return debug_output.test_summary('KuivaPseudospinFile',result_list,print_output)
