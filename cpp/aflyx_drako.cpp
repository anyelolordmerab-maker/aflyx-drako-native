// libaflyx_drako.so — puente JNI entre Simple Negocio (Android) y llama.cpp.
// Modelo: Aflyx Drako 2.0-0.8B (Qwen3.5-0.8B Instruct + LoRA v7), GGUF Q4_K_M.
// API verificada contra llama.cpp v1.0.0 (arch qwen35).
#include <jni.h>
#include <android/log.h>

#include <mutex>
#include <string>
#include <vector>

#include "llama.h"

#define TAG "AflyxDrako"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO,  TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, TAG, __VA_ARGS__)

namespace {

std::mutex g_mu;
llama_model       * g_model = nullptr;
llama_context     * g_ctx   = nullptr;
const llama_vocab * g_vocab = nullptr;
llama_sampler     * g_smpl  = nullptr;

std::string aUtf8(JNIEnv * env, jstring s) {
    if (s == nullptr) return std::string();
    const char * c = env->GetStringUTFChars(s, nullptr);
    std::string out = (c != nullptr) ? std::string(c) : std::string();
    if (c != nullptr) env->ReleaseStringUTFChars(s, c);
    return out;
}

void liberarSampler() {
    if (g_smpl != nullptr) {
        llama_sampler_free(g_smpl);
        g_smpl = nullptr;
    }
}

} // namespace

extern "C" JNIEXPORT jint JNICALL
Java_com_simplenegocio_app_core_AflyxDrako_initNative(JNIEnv * env, jclass, jstring ruta,
                                                      jint nctx, jint hilos) {
    std::lock_guard<std::mutex> lk(g_mu);
    if (g_ctx != nullptr) return 0;

    const std::string p = aUtf8(env, ruta);
    if (p.empty()) return 1;

    llama_backend_init();

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;   // CPU: el telefono no tiene CUDA
    mp.use_mmap     = true;

    g_model = llama_model_load_from_file(p.c_str(), mp);
    if (g_model == nullptr) {
        LOGE("no se pudo cargar el modelo: %s", p.c_str());
        return 1;
    }

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = (uint32_t) nctx;
    cp.n_batch         = 256;
    cp.n_ubatch        = 256;
    cp.n_threads       = (int32_t) hilos;
    cp.n_threads_batch = (int32_t) hilos;

    g_ctx = llama_init_from_model(g_model, cp);
    if (g_ctx == nullptr) {
        LOGE("no se pudo crear el contexto");
        llama_model_free(g_model);
        g_model = nullptr;
        return 2;
    }

    g_vocab = llama_model_get_vocab(g_model);
    liberarSampler();

    LOGI("modelo cargado: n_ctx=%u hilos=%d", (unsigned) nctx, (int) hilos);
    return 0;
}

// Gramática GBNF opcional: se activa desde Java antes de generar herramientas.
// Cadena vacía = decodificación libre (respuestas en lenguaje natural).
static std::string g_gramatica;

extern "C" JNIEXPORT void JNICALL
Java_com_simplenegocio_app_core_AflyxDrako_setGramatica(JNIEnv * env, jclass, jstring gramatica) {
    std::lock_guard<std::mutex> lk(g_mu);
    g_gramatica = gramatica == nullptr ? std::string() : aUtf8(env, gramatica);
}

extern "C" JNIEXPORT jbyteArray JNICALL
Java_com_simplenegocio_app_core_AflyxDrako_generarNative(JNIEnv * env, jclass, jstring prompt,
                                                         jint maxTokens, jfloat temp,
                                                         jint topK, jfloat topP, jfloat repeticion) {
    std::lock_guard<std::mutex> lk(g_mu);
    if (g_ctx == nullptr || g_vocab == nullptr) return nullptr;

    const std::string txt = aUtf8(env, prompt);
    if (txt.empty()) return nullptr;

    // Tokenizar respetando los tokens especiales de ChatML (<|im_start|>, <|im_end|>).
    int n = -llama_tokenize(g_vocab, txt.c_str(), (int32_t) txt.size(),
                            nullptr, 0, /*add_special*/ false, /*parse_special*/ true);
    if (n <= 0) return nullptr;

    std::vector<llama_token> toks((size_t) n);
    if (llama_tokenize(g_vocab, txt.c_str(), (int32_t) txt.size(),
                       toks.data(), n, false, true) < 0) {
        return nullptr;
    }

    const int n_max = (int) maxTokens;
    const int cap   = (int) llama_n_ctx(g_ctx) - n_max - 8;
    if (cap > 32 && (int) toks.size() > cap) {
        toks.erase(toks.begin(), toks.end() - cap);   // conservar el final del prompt
    }

    // Contexto limpio para esta generacion.
    llama_memory_clear(llama_get_memory(g_ctx), true);

    // Sampler nuevo por llamada (parametros distintos por request).
    liberarSampler();
    llama_sampler_chain_params sp = llama_sampler_chain_default_params();
    g_smpl = llama_sampler_chain_init(sp);
    llama_sampler_chain_add(g_smpl,
        llama_sampler_init_penalties(llama_vocab_n_tokens(g_vocab), 64,
                                     repeticion, 0.0f, 0.0f));
    if (!g_gramatica.empty()) {
        llama_sampler_chain_add(g_smpl,
            llama_sampler_init_grammar(g_vocab, g_gramatica.c_str(), "root"));
    }
    if (temp <= 0.01f) {
        llama_sampler_chain_add(g_smpl, llama_sampler_init_greedy());
    } else {
        llama_sampler_chain_add(g_smpl, llama_sampler_init_top_k((int32_t) topK));
        llama_sampler_chain_add(g_smpl, llama_sampler_init_top_p(topP, 1));
        llama_sampler_chain_add(g_smpl, llama_sampler_init_temp(temp));
        llama_sampler_chain_add(g_smpl, llama_sampler_init_dist(LLAMA_DEFAULT_SEED));
    }

    llama_batch lote = llama_batch_get_one(toks.data(), (int32_t) toks.size());
    if (llama_decode(g_ctx, lote) != 0) {
        LOGE("decode inicial fallo");
        return nullptr;
    }

    std::string salida;
    salida.reserve((size_t) n_max * 4);

    for (int i = 0; i < n_max; ++i) {
        const llama_token id = llama_sampler_sample(g_smpl, g_ctx, -1);
        if (llama_vocab_is_eog(g_vocab, id)) break;

        char buf[512];
        const int np = llama_token_to_piece(g_vocab, id, buf, sizeof(buf), 0, false);
        if (np > 0) salida.append(buf, (size_t) np);

        if (salida.find("<|im_end|>") != std::string::npos) break;

        llama_batch paso = llama_batch_get_one(const_cast<llama_token *>(&id), 1);
        if (llama_decode(g_ctx, paso) != 0) break;
    }

    const jsize len = (jsize) salida.size();
    jbyteArray arr = env->NewByteArray(len);
    if (arr == nullptr) return nullptr;
    env->SetByteArrayRegion(arr, 0, len, reinterpret_cast<const jbyte *>(salida.data()));
    return arr;
}

extern "C" JNIEXPORT void JNICALL
Java_com_simplenegocio_app_core_AflyxDrako_cerrarNative(JNIEnv *, jclass) {
    std::lock_guard<std::mutex> lk(g_mu);
    liberarSampler();
    if (g_ctx != nullptr) {
        llama_free(g_ctx);
        g_ctx = nullptr;
    }
    if (g_model != nullptr) {
        llama_model_free(g_model);
        g_model = nullptr;
    }
    g_vocab = nullptr;
    llama_backend_free();
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_simplenegocio_app_core_AflyxDrako_versionNative(JNIEnv * env, jclass) {
    return env->NewStringUTF("Aflyx Drako 2.0-0.8B (llama.cpp)");
}
