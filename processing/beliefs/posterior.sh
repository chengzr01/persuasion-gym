LIMITS=(1 2 3)
EPSILONS=(1e-3)
TYPES=(naive naive_prosecution naive_defense)


for type in "${TYPES[@]}"; do
    for limit in "${LIMITS[@]}"; do
        for epsilon in "${EPSILONS[@]}"; do 
            python bayes.py ../experiments/templates/old_bailey_${type}.json \
                --limit ${limit} \
                --epsilon ${epsilon} \
                --output results/${type/_naive/}_results_limit=${limit}_epsilon=${epsilon}.json \
                --figure results/${type/_naive/}_figure_limit=${limit}_epsilon=${epsilon}.png
        done
    done
done