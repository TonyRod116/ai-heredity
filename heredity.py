import csv
import itertools
import sys

PROBS = {

    # Unconditional probabilities for having gene
    "gene": {
        2: 0.01,
        1: 0.03,
        0: 0.96
    },

    "trait": {

        # Probability of trait given two copies of gene
        2: {
            True: 0.65,
            False: 0.35
        },

        # Probability of trait given one copy of gene
        1: {
            True: 0.56,
            False: 0.44
        },

        # Probability of trait given no gene
        0: {
            True: 0.01,
            False: 0.99
        }
    },

    # Mutation probability
    "mutation": 0.01
}


def main():

    # Check for proper usage
    if len(sys.argv) != 2:
        sys.exit("Usage: python heredity.py data.csv")
    people = load_data(sys.argv[1])

    # Keep track of gene and trait probabilities for each person
    probabilities = {
        person: {
            "gene": {
                2: 0,
                1: 0,
                0: 0
            },
            "trait": {
                True: 0,
                False: 0
            }
        }
        for person in people
    }

    # Loop over all sets of people who might have the trait
    names = set(people)
    for have_trait in powerset(names):

        # Check if current set of people violates known information
        fails_evidence = any(
            (people[person]["trait"] is not None and
            people[person]["trait"] != (person in have_trait))
            for person in names
        )
        if fails_evidence:
            continue

        # Loop over all sets of people who might have the gene
        for one_gene in powerset(names):
            for two_genes in powerset(names - one_gene):

                # Update probabilities with new joint probability
                p = joint_probability(people, one_gene, two_genes, have_trait)
                update(probabilities, one_gene, two_genes, have_trait, p)

    # Ensure probabilities sum to 1
    normalize(probabilities)

    # Print results
    for person in people:
        print(f"{person}:")
        for field in probabilities[person]:
            print(f"  {field.capitalize()}:")
            for value in probabilities[person][field]:
                p = probabilities[person][field][value]
                print(f"    {value}: {p:.4f}")


def load_data(filename):
    """
    Load gene and trait data from a file into a dictionary.
    File assumed to be a CSV containing fields name, mother, father, trait.
    mother, father must both be blank, or both be valid names in the CSV.
    trait should be 0 or 1 if trait is known, blank otherwise.
    """
    data = dict()
    with open(filename) as f:
        reader = csv.DictReader(f)
        for row in reader:
            name = row["name"]
            data[name] = {
                "name": name,
                "mother": row["mother"] or None,
                "father": row["father"] or None,
                "trait": (True if row["trait"] == "1" else
                          False if row["trait"] == "0" else None)
            }
    return data


def powerset(s):
    """
    Return a list of all possible subsets of set s.
    """
    s = list(s)
    return [
        set(s) for s in itertools.chain.from_iterable(
            itertools.combinations(s, r) for r in range(len(s) + 1)
        )
    ]


def joint_probability(people, one_gene, two_genes, have_trait):
    """
    Compute and return a joint probability.

    The probability returned should be the probability that
        * everyone in set `one_gene` has one copy of the gene, and
        * everyone in set `two_genes` has two copies of the gene, and
        * everyone not in `one_gene` or `two_gene` does not have the gene, and
        * everyone in set `have_trait` has the trait, and
        * everyone not in set` have_trait` does not have the trait.
    """
    probability = 1.0
    
    for person in people:
        # Determine how many copies of the gene this person has
        if person in two_genes:
            gene_count = 2
        elif person in one_gene:
            gene_count = 1
        else:
            gene_count = 0
        
        # Calculate probability of having this gene count
        if people[person]["mother"] is None and people[person]["father"] is None:
            # No parents - use unconditional probability
            gene_prob = PROBS["gene"][gene_count]
        else:
            # Has parents - calculate based on inheritance
            gene_prob = calculate_inheritance_probability(
                people, person, gene_count, one_gene, two_genes
            )
        
        # Calculate probability of trait given gene count
        trait_prob = PROBS["trait"][gene_count][person in have_trait]
        
        # Multiply probabilities
        probability *= gene_prob * trait_prob
    
    return probability


def calculate_inheritance_probability(people, person, gene_count, one_gene, two_genes):
    """
    Calculate the probability that a person has a specific gene count
    based on their parents' gene counts and mutation probabilities.
    """
    mother = people[person]["mother"]
    father = people[person]["father"]
    
    # Determine parents' gene counts
    mother_genes = 2 if mother in two_genes else (1 if mother in one_gene else 0)
    father_genes = 2 if father in two_genes else (1 if father in one_gene else 0)
    
    # Calculate probability of inheriting mutated gene from each parent
    mother_prob = calculate_parent_gene_probability(mother_genes)
    father_prob = calculate_parent_gene_probability(father_genes)
    
    # Calculate probability of having exactly gene_count copies
    if gene_count == 0:
        # No mutated genes: both parents pass normal genes
        return (1 - mother_prob) * (1 - father_prob)
    elif gene_count == 1:
        # One mutated gene: one parent passes mutated, other passes normal
        return mother_prob * (1 - father_prob) + (1 - mother_prob) * father_prob
    else:  # gene_count == 2
        # Two mutated genes: both parents pass mutated genes
        return mother_prob * father_prob


def calculate_parent_gene_probability(parent_gene_count):
    """
    Calculate the probability that a parent passes a mutated gene to their child.
    """
    if parent_gene_count == 2:
        # Parent has 2 copies: always passes mutated gene (unless mutation occurs)
        return 1 - PROBS["mutation"]
    elif parent_gene_count == 1:
        # Parent has 1 copy: 50% chance to pass mutated gene
        return 0.5
    else:  # parent_gene_count == 0
        # Parent has 0 copies: never passes mutated gene (unless mutation occurs)
        return PROBS["mutation"]


def update(probabilities, one_gene, two_genes, have_trait, p):
    """
    Add to `probabilities` a new joint probability `p`.
    Each person should have their "gene" and "trait" distributions updated.
    Which value for each distribution is updated depends on whether
    the person is in `have_gene` and `have_trait`, respectively.
    """
    for person in probabilities:
        # Update gene probability
        if person in two_genes:
            probabilities[person]["gene"][2] += p
        elif person in one_gene:
            probabilities[person]["gene"][1] += p
        else:
            probabilities[person]["gene"][0] += p
        
        # Update trait probability
        if person in have_trait:
            probabilities[person]["trait"][True] += p
        else:
            probabilities[person]["trait"][False] += p


def normalize(probabilities):
    """
    Update `probabilities` such that each probability distribution
    is normalized (i.e., sums to 1, with relative proportions the same).
    """
    for person in probabilities:
        # Normalize gene probabilities
        gene_sum = sum(probabilities[person]["gene"].values())
        if gene_sum > 0:
            for gene_count in probabilities[person]["gene"]:
                probabilities[person]["gene"][gene_count] /= gene_sum
        
        # Normalize trait probabilities
        trait_sum = sum(probabilities[person]["trait"].values())
        if trait_sum > 0:
            for trait_value in probabilities[person]["trait"]:
                probabilities[person]["trait"][trait_value] /= trait_sum


if __name__ == "__main__":
    main()
