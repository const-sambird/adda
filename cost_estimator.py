import psycopg

class CostEstimator:
    def __init__(self, replicas, candidates, workload, templates, n_templates):
        self.replica = replicas[0]
        self.candidates = candidates
        self.workload = workload
        self.templates = templates
        self.n_candidates = len(candidates)
        self.n_templates = n_templates
        self.baseline = []
        self.benefits = None  # raw (un-normalised) single-index benefits
    
    def get_benefits(self):
        baseline = [0 for _ in range(self.n_templates)]
        benefits = []
        for _ in range(self.n_candidates):
            benefits.append([0 for _ in range(self.n_templates)])
        
        with psycopg.connect(self.replica.connection_string) as conn:
            with conn.cursor() as cur:
                # compute baseline
                print('+ computing baseline query costs...')
                for idx, query in enumerate(self.workload):
                    for statement in query.split(';'):
                        statement = statement.lower()
                        if 'create view' in statement or 'drop view' in statement:
                            cur.execute(statement)
                        elif 'select' in statement or 'update' in statement or 'insert' in statement or 'delete' in statement:
                            cur.execute('EXPLAIN (FORMAT JSON) %s' % statement)
                            if after_timing := cur.fetchone()[0][0]['Plan']['Total Cost']:
                                baseline[self.templates[idx]] += int(after_timing)
                print('+ computing index candidate benefits for each query type')
                for i_candidate, candidate in enumerate(self.candidates):
                    print('-', i_candidate + 1, '/', self.n_candidates)
                    cur.execute('SELECT indexrelid FROM hypopg_create_index($$%s$$);' % candidate.create_str())

                    query_costs = [0 for _ in range(self.n_templates)]

                    for i_query, query in enumerate(self.workload):
                        for statement in query.split(';'):
                            statement = statement.lower()
                            if 'create view' in statement or 'drop view' in statement:
                                cur.execute(statement)
                            elif 'select' in statement or 'update' in statement or 'insert' in statement or 'delete' in statement:
                                cur.execute('EXPLAIN (FORMAT JSON) %s' % statement)
                                if after_timing := cur.fetchone()[0][0]['Plan']['Total Cost']:
                                    query_costs[self.templates[i_query]] += int(after_timing)
                    
                    for template in range(self.n_templates):
                        benefits[i_candidate][template] = baseline[template] - query_costs[template]
                    
                    cur.execute('SELECT hypopg_reset();')
        
        self.baseline = baseline
        # keep a private copy: callers normalise `benefits` in place
        self.benefits = [row[:] for row in benefits]

        return benefits

    def _template_costs(self, cur):
        """Total optimiser cost of the workload per template under the current hypothetical indexes."""
        query_costs = [0 for _ in range(self.n_templates)]
        for i_query, query in enumerate(self.workload):
            for statement in query.split(';'):
                statement = statement.lower()
                if 'create view' in statement or 'drop view' in statement:
                    cur.execute(statement)
                elif 'select' in statement or 'update' in statement or 'insert' in statement or 'delete' in statement:
                    cur.execute('EXPLAIN (FORMAT JSON) %s' % statement)
                    if after_timing := cur.fetchone()[0][0]['Plan']['Total Cost']:
                        query_costs[self.templates[i_query]] += int(after_timing)
        return query_costs

    def get_interactions(self, min_abs=0):
        """
        First-order index interactions, per template, for every candidate pair
        (i, j) with i < j:

            u_ij[t] = B_t({i,j}) - B_t({i}) - B_t({j}),  B_t(S) = cost_t(empty) - cost_t(S)

        u > 0: synergy (the pair helps more than the sum of its parts)
        u < 0: redundancy/overlap (the pair helps less than the sum)

        Must be called after get_benefits(). To keep the number of what-if
        calls down, only pairs that both help at least one common template are
        evaluated. Pairs whose interaction is <= min_abs everywhere are dropped.
        Returns {(i, j): [u_ij[t] for each template]}.
        """
        if self.benefits is None or not self.baseline:
            raise RuntimeError('call get_benefits() before get_interactions()')

        pairs = [
            (i, j)
            for i in range(self.n_candidates)
            for j in range(i + 1, self.n_candidates)
            if any(self.benefits[i][t] and self.benefits[j][t] for t in range(self.n_templates))
        ]
        interactions = {}

        with psycopg.connect(self.replica.connection_string) as conn:
            with conn.cursor() as cur:
                print('+ computing pairwise index interactions (%d candidate pairs)' % len(pairs))
                for n, (i, j) in enumerate(pairs):
                    print('-', n + 1, '/', len(pairs))
                    for c in (i, j):
                        cur.execute('SELECT indexrelid FROM hypopg_create_index($$%s$$);' % self.candidates[c].create_str())
                    pair_costs = self._template_costs(cur)
                    cur.execute('SELECT hypopg_reset();')

                    u_ij = [0 for _ in range(self.n_templates)]
                    for t in range(self.n_templates):
                        joint_benefit = self.baseline[t] - pair_costs[t]
                        u_ij[t] = joint_benefit - self.benefits[i][t] - self.benefits[j][t]
                        if abs(u_ij[t]) <= min_abs:
                            u_ij[t] = 0
                    if any(u_ij):
                        interactions[(i, j)] = u_ij

        return interactions

    def get_storage_costs(self):
        costs = [0 for _ in range(self.n_candidates)]

        with psycopg.connect(self.replica.connection_string) as conn:
            with conn.cursor() as cur:
                print('+ computing storage costs for each index candidate')
                for i, candidate in enumerate(self.candidates):
                    cur.execute('SELECT indexrelid FROM hypopg_create_index($$%s$$);' % candidate.create_str())
                    virtual_oid = cur.fetchone()[0]
                    cur.execute('SELECT hypopg_relation_size(%s) FROM hypopg_list_indexes;' % virtual_oid)
                    computed_size = cur.fetchone()[0]
                    cur.execute('SELECT hypopg_drop_index(%s);' % virtual_oid)
                    costs[i] = computed_size
        
        return costs

    def get_baseline(self):
        return self.baseline