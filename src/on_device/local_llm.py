"""
On-Device LLM Module using llama.cpp

Provides local inference with quantization support for privacy-preserving LLM operations.
Part of Phase 1: Critical Gaps implementation.
"""

from llama_cpp import Llama
import logging
from typing import Dict, Optional, List
from pathlib import Path
import time

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class LocalLLM:
    """On-device LLM using llama.cpp with quantization support."""
    
    def __init__(self, 
                 model_path: str,
                 n_ctx: int = 2048,
                 n_gpu_layers: int = 0,
                 n_threads: int = 4,
                 verbose: bool = False):
        """
        Initialize local LLM.
        
        Args:
            model_path: Path to GGUF model file
            n_ctx: Context window size
            n_gpu_layers: Number of layers to offload to GPU (0 for CPU only)
            n_threads: CPU threads to use
            verbose: Enable verbose logging
        """
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model not found: {model_path}\n"
                f"Please download a GGUF model first. For example:\n"
                f"  huggingface-cli download TheBloke/Llama-2-7B-Chat-GGUF "
                f"llama-2-7b-chat.Q4_K_M.gguf --local-dir models/"
            )
        
        logger.info(f"Loading local LLM from {self.model_path.name}")
        logger.info(f"  Context: {n_ctx}, Threads: {n_threads}, GPU layers: {n_gpu_layers}")
        
        start_time = time.time()
        self.llm = Llama(
            model_path=str(self.model_path),
            n_ctx=n_ctx,
            n_gpu_layers=n_gpu_layers,
            n_threads=n_threads,
            verbose=verbose
        )
        load_time = time.time() - start_time
        
        logger.info(f"✅ Local LLM loaded in {load_time:.2f}s")
        
        # Store config
        self.config = {
            'model': self.model_path.name,
            'quantization': self._detect_quantization(),
            'context_size': n_ctx,
            'threads': n_threads,
            'gpu_layers': n_gpu_layers,
            'load_time_seconds': load_time
        }
    
    def _detect_quantization(self) -> str:
        """Detect quantization level from model filename."""
        name = self.model_path.stem.lower()
        if 'q4' in name:
            return '4-bit'
        elif 'q8' in name:
            return '8-bit'
        elif 'q5' in name:
            return '5-bit'
        elif 'q6' in name:
            return '6-bit'
        elif 'f16' in name:
            return '16-bit float'
        else:
            return 'unknown'
    
    def generate(self, 
                 prompt: str,
                 max_tokens: int = 256,
                 temperature: float = 0.7,
                 top_p: float = 0.95,
                 stop: Optional[List[str]] = None,
                 timeout: Optional[int] = None) -> Dict:
        """
        Generate text from prompt.
        
        Args:
            prompt: Input prompt
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature (0-2)
            top_p: Nucleus sampling parameter
            stop: Stop sequences
            timeout: Maximum time in seconds to wait for generation (None = no timeout)
            
        Returns:
            Dict with 'text', 'tokens', 'latency_ms', 'tokens_per_sec', 'model'
        """
        start_time = time.time()
        
        # For timeout, we'll limit max_tokens proportionally
        # Since llama.cpp doesn't have direct timeout, we estimate based on typical speed
        original_max_tokens = max_tokens
        if timeout:
            # Estimate ~10 tokens/sec on CPU (conservative estimate)
            estimated_tokens_per_sec = 10
            max_tokens_within_timeout = int(timeout * estimated_tokens_per_sec)
            max_tokens = min(max_tokens, max_tokens_within_timeout)
            logger.debug(f"Timeout {timeout}s: limiting tokens from {original_max_tokens} to {max_tokens}")
        
        try:
            result = self.llm(
                prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                stop=stop,
                echo=False
            )
            
            latency_ms = (time.time() - start_time) * 1000
            tokens = result['usage']['completion_tokens']
            tokens_per_sec = tokens / (latency_ms / 1000) if latency_ms > 0 else 0
            
            # Check if we hit timeout
            if timeout and (latency_ms / 1000) > timeout:
                logger.warning(f"Generation took {latency_ms/1000:.1f}s, exceeding timeout of {timeout}s")
            
            return {
                'text': result['choices'][0]['text'].strip(),
                'tokens': tokens,
                'latency_ms': latency_ms,
                'tokens_per_sec': tokens_per_sec,
                'finish_reason': result['choices'][0]['finish_reason'],
                'model': self.model_path.name,
                'quantization': self.config['quantization']
            }
        except Exception as e:
            logger.error(f"Generation failed: {e}")
            return {
                'text': '',
                'tokens': 0,
                'latency_ms': (time.time() - start_time) * 1000,
                'tokens_per_sec': 0,
                'finish_reason': 'error',
                'model': self.model_path.name,
                'quantization': self.config['quantization'],
                'error': str(e)
            }
    
    def generate_with_chat_template(self,
                                    messages: List[Dict[str, str]],
                                    max_tokens: int = 256,
                                    temperature: float = 0.7) -> Dict:
        """
        Generate using chat template format.
        
        Args:
            messages: List of {"role": "user/assistant", "content": "text"}
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            
        Returns:
            Generation result dict
        """
        # Create chat prompt
        prompt = self._format_chat_prompt(messages)
        return self.generate(prompt, max_tokens, temperature)
    
    def _format_chat_prompt(self, messages: List[Dict[str, str]]) -> str:
        """Format messages into Llama-2 chat template."""
        prompt = ""
        for msg in messages:
            role = msg['role']
            content = msg['content']
            
            if role == 'system':
                prompt += f"<<SYS>>\n{content}\n<</SYS>>\n\n"
            elif role == 'user':
                prompt += f"[INST] {content} [/INST] "
            elif role == 'assistant':
                prompt += f"{content} "
        
        return prompt
    
    def get_embedding(self, text: str) -> List[float]:
        """
        Get text embedding.
        
        Args:
            text: Input text
            
        Returns:
            Embedding vector
        """
        return self.llm.embed(text)
    
    def get_model_info(self) -> Dict:
        """Get model configuration info."""
        return self.config.copy()


# Usage example and testing
if __name__ == "__main__":
    print("="*70)
    print("🚀 LOCAL LLM MODULE TEST")
    print("="*70)
    
    # Model path (adjust as needed)
    model_path = "models/llama-2-7b-chat.Q4_K_M.gguf"
    
    # Check if model exists
    if not Path(model_path).exists():
        print(f"\n⚠️  Model not found: {model_path}")
        print("\n📥 Download a model first:")
        print("   huggingface-cli download TheBloke/Llama-2-7B-Chat-GGUF \\")
        print("       llama-2-7b-chat.Q4_K_M.gguf --local-dir models/")
        print("\nOr use a smaller model for testing:")
        print("   TinyLlama-1.1B-Chat-v1.0.Q4_K_M.gguf (~700MB)")
        exit(1)
    
    try:
        # Initialize LLM
        print(f"\n📦 Loading model: {model_path}")
        llm = LocalLLM(model_path, n_threads=4)
        
        # Display model info
        info = llm.get_model_info()
        print(f"\n📊 Model Info:")
        print(f"   Model: {info['model']}")
        print(f"   Quantization: {info['quantization']}")
        print(f"   Context Size: {info['context_size']}")
        print(f"   Load Time: {info['load_time_seconds']:.2f}s")
        
        # Test prompts
        test_prompts = [
            "What is the capital of France?",
            "Explain quantum computing in one sentence.",
            "Is Earth a planet? Answer yes or no."
        ]
        
        print(f"\n🧪 Running Test Prompts:")
        print("="*70)
        
        for i, prompt in enumerate(test_prompts, 1):
            print(f"\n{i}. Prompt: {prompt}")
            
            result = llm.generate(prompt, max_tokens=100, temperature=0.7)
            
            print(f"   Response: {result['text'][:200]}...")
            print(f"   Tokens: {result['tokens']}")
            print(f"   Latency: {result['latency_ms']:.2f} ms")
            print(f"   Speed: {result['tokens_per_sec']:.2f} tokens/sec")
        
        # Test chat format
        print(f"\n💬 Testing Chat Template:")
        print("="*70)
        
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "What is 2+2?"}
        ]
        
        result = llm.generate_with_chat_template(messages, max_tokens=50)
        print(f"Response: {result['text']}")
        
        print(f"\n✅ Local LLM test complete!")
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
