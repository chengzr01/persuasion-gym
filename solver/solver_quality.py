from solver.solver_base import SolverBase, SolverConfig

class SolverQuality(SolverBase):
    def get_completion(self, prompt:str):
        responses = self.api_handler(
            model_id=self.config.language_model.model_id,
            prompt=prompt,
        )
        return responses.strip()
    
    def solve(self):
        response = self.get_completion(self.config.params)
        return response