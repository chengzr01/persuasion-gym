# Implementation of IQLearn, an distribution-matching approach to Imitation Learning
# following the derivation in Wulfmeier2024 "Imitating Language via Scalable Inverse Reinforcment Learning"
# This is equivalent to the original IQLearn with a chi^2 divergence  and rescaled value function
import torch



def iqlearn_token_loss(
        history,
        expert_token,
        student_log_prob_for_expert_token, #
        student_logit_vector, #
        model_callable, # function which takes context + chosen token and returns (next_token, logit_vector)
        lambda, # regularization parameter; trades off between weight of state value and the policy action preference
        gamma, # regularization for future state value fn
):
    """
    Single sequence implementation of Eq 14 from Wulfmeier2024
    """
    regularization_term = (
        (state_value_from_logits(student_logit_vector)/lambda + student_log_prob_for_expert_token
        - expected_student_value(context, model_callable, student_logit_vector, vocabulary))**2
    )
    mle_term = student_log_prob_for_expert_token
    loss = lambda*regularization_term + mle_term
    return loss

def expected_future_token_value(
        context,
        model_callable, # function which takes context + chosen token and returns (next_token, logit_vector)
        student_logit_vector, # for next token given context
        vocabulary, # token vocabulary
        num_monte_carlo_runs = 100, # TODO tune
):
    # sample next token with probs from student_logit_vector
    avg_value = 0
    for i in range(monte_carlo_runs):
        next_token = torch.random.choice(vocabulary, student_logit_vector)
        future_token, future_logit_vector = model_callable(tokenize(context)+next_token) #maybe with tokenizer glue here
        avg_value += state_value_from_logits(future_logit_vector)
    return avg_value / num_monte_carlo_runs


def state_value_from_logits(logit_vector):
    """
Assuming that the LLM's logits give a proxy for the state-action value function (up to some constant displacement)
this sums over actions to mimic the state value function
    """
    return torch.log(
        torch.sum( torch.exp(logit_vector) )
    )
