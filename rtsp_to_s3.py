#!/usr/bin/env python3
"""
Script para gravar vídeos de múltiplas câmeras RTSP em chunks de 1 minuto
e fazer upload automático para bucket S3.

Dependências:
    pip install boto3

Além disso, precisa do ffmpeg instalado:
    sudo apt-get install ffmpeg

Uso:
    python rtsp_to_s3.py
"""

import configparser
import logging
import os
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import List

import boto3

# ============================================================================
# CONFIGURAÇÕES GLOBAIS - EDITE AQUI
# ============================================================================

# Configurações AWS
AWS_CREDENTIALS_FILE = os.path.expanduser(".aws/credentials")
AWS_CONFIG_FILE = os.path.expanduser(".aws/config")
AWS_PROFILE = "default"

# Configurações do S3
S3_BUCKET = "selbetti-maravilhas-do-lar-data"
S3_PREFIX = "cameras"

# Diretório local temporário para bufferizar vídeos antes do upload
LOCAL_BUFFER_DIR = "tmp/rtsp_buffer"

# Lista de câmeras RTSP
CAMERAS = [
    {
        "id": "DVR_92_Canal_6-Vidro",
        "rtsp_url": "rtsp://User:Adm%231234%40@192.168.1.92:554/cam/realmonitor?channel=6&subtype=0",
    },
    {
        "id": "DVR_91_Canal_32-Entrada_Fundo",
        "rtsp_url": "rtsp://User:Adm%231234%40@192.168.1.91:554/cam/realmonitor?channel=32&subtype=0",
    },
    {
        "id": "DVR_92_Canal_10-Passantes_Esquerda",
        "rtsp_url": "rtsp://User:Adm%231234%40@192.168.1.92:554/cam/realmonitor?channel=10&subtype=0",
    },
    {
        "id": "DVR_92_Canal_14-Entrada_Organizadores_Plasticos",
        "rtsp_url": "rtsp://User:Adm%231234%40@192.168.1.92:554/cam/realmonitor?channel=14&subtype=0",
    },
    {
        "id": "DVR_92_Canal_19-Potes",
        "rtsp_url": "rtsp://User:Adm%231234%40@192.168.1.92:554/cam/realmonitor?channel=19&subtype=0",
    },
    {
        "id": "DVR_92_Canal_21-Filas",
        "rtsp_url": "rtsp://User:Adm%231234%40@192.168.1.92:554/cam/realmonitor?channel=21&subtype=0",
    },
    {
        "id": "DVR_92_Canal_3-Checkout_01",
        "rtsp_url": "rtsp://User:Adm%231234%40@192.168.1.92:554/cam/realmonitor?channel=3&subtype=0",
    },
    {
        "id": "DVR_92_Canal_5-Entrada_Self_Checkout",
        "rtsp_url": "rtsp://User:Adm%231234%40@192.168.1.92:554/cam/realmonitor?channel=5&subtype=0",
    },
    {
        "id": "DVR_92_Canal_7-Entrada_Checkout_03",
        "rtsp_url": "rtsp://User:Adm%231234%40@192.168.1.92:554/cam/realmonitor?channel=7&subtype=0",
    },
    {
        "id": "DVR_92_Canal_8-Entrada_Checkout_02",
        "rtsp_url": "rtsp://User:Adm%231234%40@192.168.1.92:554/cam/realmonitor?channel=8&subtype=0",
    },
]

# Duração de cada chunk de gravação em segundos
CHUNK_DURATION = 60

# ============================================================================
# FIM DAS CONFIGURAÇÕES
# ============================================================================

# Configuração de logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[logging.FileHandler("log/rtsp_recorder.log"), logging.StreamHandler()],
)
logger = logging.getLogger(__name__)


def read_aws_credentials():
    """
    Lê as credenciais AWS do arquivo ~/.aws/credentials

    Returns:
        dict: Dicionário com access_key, secret_key e region
    """
    credentials = {}

    # Ler credenciais
    if os.path.exists(AWS_CREDENTIALS_FILE):
        config = configparser.ConfigParser()
        config.read(AWS_CREDENTIALS_FILE)

        if AWS_PROFILE in config:
            credentials["aws_access_key_id"] = config[AWS_PROFILE].get(
                "aws_access_key_id"
            )
            credentials["aws_secret_access_key"] = config[AWS_PROFILE].get(
                "aws_secret_access_key"
            )
            logger.info(f"✓ Credenciais AWS carregadas do perfil '{AWS_PROFILE}'")
        else:
            logger.error(
                f"✗ Perfil '{AWS_PROFILE}' não encontrado em {AWS_CREDENTIALS_FILE}"
            )
            logger.info(f"Perfis disponíveis: {', '.join(config.sections())}")
            sys.exit(1)
    else:
        logger.error(f"✗ Arquivo de credenciais não encontrado: {AWS_CREDENTIALS_FILE}")
        logger.info("Crie o arquivo ~/.aws/credentials ou configure as credenciais")
        sys.exit(1)

    # Ler região (opcional, do arquivo config ou usar default)
    region = None
    if os.path.exists(AWS_CONFIG_FILE):
        config = configparser.ConfigParser()
        config.read(AWS_CONFIG_FILE)

        section_name = (
            f"profile {AWS_PROFILE}" if AWS_PROFILE != "default" else "default"
        )
        if section_name in config:
            region = config[section_name].get("region")

    # Se não encontrou região no config, usar variável de ambiente ou default
    if not region:
        region = os.environ.get("AWS_DEFAULT_REGION", "us-east-1")

    credentials["region_name"] = region
    logger.info(f"✓ Região AWS: {region}")

    # Validar se as credenciais foram carregadas
    if not credentials.get("aws_access_key_id") or not credentials.get(
        "aws_secret_access_key"
    ):
        logger.error("✗ Credenciais AWS incompletas!")
        sys.exit(1)

    return credentials


def create_s3_client():
    """
    Cria cliente S3 com credenciais do arquivo ~/.aws/credentials

    Returns:
        boto3.client: Cliente S3 configurado
    """
    try:
        credentials = read_aws_credentials()

        s3_client = boto3.client(
            "s3",
            aws_access_key_id=credentials["aws_access_key_id"],
            aws_secret_access_key=credentials["aws_secret_access_key"],
            region_name=credentials["region_name"],
        )

        # Testar conexão listando buckets
        logger.info("✓ Testando conexão com AWS S3...")
        buckets = s3_client.list_buckets()
        logger.info(
            f"✓ Conexão bem-sucedida! Buckets disponíveis: {len(buckets['Buckets'])}"
        )

        # Verificar se o bucket configurado existe
        bucket_exists = any(b["Name"] == S3_BUCKET for b in buckets["Buckets"])
        if bucket_exists:
            logger.info(f"✓ Bucket '{S3_BUCKET}' encontrado")
        else:
            logger.warning(f"⚠ Bucket '{S3_BUCKET}' não encontrado!")
            logger.info(
                f"Buckets disponíveis: {[b['Name'] for b in buckets['Buckets']]}"
            )

        return s3_client

    except Exception as e:
        logger.error(f"✗ Erro ao criar cliente S3: {e}")
        logger.info("Verifique suas credenciais AWS em ~/.aws/credentials")
        sys.exit(1)


class CameraRecorder:
    """Classe para gravar e fazer upload de uma câmera específica"""

    def __init__(
        self,
        camera_id: str,
        rtsp_url: str,
        s3_client,
        s3_bucket: str,
        s3_prefix: str = "",
        local_buffer_dir: str = "/tmp/rtsp_buffer",
    ):
        self.camera_id = camera_id
        self.rtsp_url = rtsp_url
        self.s3_client = s3_client
        self.s3_bucket = s3_bucket
        self.s3_prefix = s3_prefix
        self.local_buffer_dir = Path(local_buffer_dir) / camera_id
        self.running = False
        self.process = None

        # Criar diretório de buffer local
        self.local_buffer_dir.mkdir(parents=True, exist_ok=True)

    def generate_filename(self) -> str:
        """Gera nome do arquivo no formato cameraX_YYYYMMDD_HHMMSS.mp4"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return f"{self.camera_id}_{timestamp}.mp4"

    def get_local_path(self, filename: str) -> Path:
        """Retorna caminho local completo para o arquivo"""
        return self.local_buffer_dir / filename

    def get_s3_key(self, filename: str) -> str:
        """Retorna a chave S3 completa para o arquivo"""
        if self.s3_prefix:
            return f"{self.s3_prefix}/{filename}"
        return filename

    def upload_to_s3(self, local_file: Path, s3_key: str) -> bool:
        """Faz upload do arquivo para S3"""
        try:
            file_size = local_file.stat().st_size
            logger.info(
                f"[{self.camera_id}] Iniciando upload: {local_file.name} ({file_size / (1024*1024):.2f} MB) -> s3://{self.s3_bucket}/{s3_key}"
            )

            # Fazer upload
            self.s3_client.upload_file(
                str(local_file),
                self.s3_bucket,
                s3_key,
                ExtraArgs={"ContentType": "video/mp4"},
            )

            # Verificar se o upload foi bem-sucedido verificando se o objeto existe no S3
            try:
                response = self.s3_client.head_object(Bucket=self.s3_bucket, Key=s3_key)
                s3_size = response["ContentLength"]

                if s3_size == file_size:
                    logger.info(
                        f"[{self.camera_id}] ✓ Upload concluído e verificado: {s3_key} ({s3_size / (1024*1024):.2f} MB)"
                    )
                    return True
                else:
                    logger.error(
                        f"[{self.camera_id}] ✗ Tamanho do arquivo no S3 difere do local! Local: {file_size}, S3: {s3_size}"
                    )
                    return False

            except Exception as e:
                logger.error(
                    f"[{self.camera_id}] ✗ Erro ao verificar upload no S3: {e}"
                )
                return False

        except Exception as e:
            logger.error(
                f"[{self.camera_id}] ✗ Erro no upload de {local_file.name}: {e}"
            )
            return False

    def cleanup_local_file(self, local_file: Path):
        """Remove arquivo local após upload bem-sucedido"""
        try:
            if not local_file.exists():
                logger.warning(
                    f"[{self.camera_id}] Arquivo não existe para deletar: {local_file.name}"
                )
                return

            # Verificar permissões antes de deletar
            file_size = local_file.stat().st_size
            logger.info(
                f"[{self.camera_id}] Deletando arquivo local: {local_file.name} ({file_size / (1024*1024):.2f} MB)"
            )

            # Deletar arquivo
            local_file.unlink()

            # Confirmar deleção
            if not local_file.exists():
                logger.info(
                    f"[{self.camera_id}] ✓ Arquivo local removido com sucesso: {local_file.name}"
                )
            else:
                logger.error(
                    f"[{self.camera_id}] ✗ Arquivo ainda existe após tentar deletar: {local_file.name}"
                )

        except PermissionError as e:
            logger.error(
                f"[{self.camera_id}] ✗ Sem permissão para deletar {local_file.name}: {e}"
            )
        except OSError as e:
            logger.error(
                f"[{self.camera_id}] ✗ Erro de sistema ao deletar {local_file.name}: {e}"
            )
        except Exception as e:
            logger.error(
                f"[{self.camera_id}] ✗ Erro inesperado ao deletar {local_file.name}: {e}"
            )

    def record_chunk(self):
        """Grava um chunk usando ffmpeg"""
        filename = self.generate_filename()
        local_path = self.get_local_path(filename)
        s3_key = self.get_s3_key(filename)

        ffmpeg_cmd = [
            "ffmpeg",
            "-rtsp_transport",
            "tcp",
            "-stimeout",
            "10000000",  # timeout de socket RTSP: 10s (em microssegundos)
            "-i",
            self.rtsp_url,
            "-t",
            str(CHUNK_DURATION),
            "-c:v",
            "copy",
            "-c:a",
            "copy",
            "-f",
            "mp4",
            "-movflags",
            "+faststart",
            "-y",
            str(local_path),
        ]

        try:
            logger.info(f"[{self.camera_id}] Iniciando gravação: {filename}")

            self.process = subprocess.Popen(
                ffmpeg_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE
            )

            try:
                # Timeout = duração do chunk + 30s de margem para finalizar o arquivo
                _, stderr = self.process.communicate(timeout=CHUNK_DURATION + 30)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.communicate()
                logger.warning(
                    f"[{self.camera_id}] ffmpeg travou e foi encerrado (timeout). Reiniciando na próxima iteração."
                )
                return

            # Término normal por sinal durante shutdown — não é erro
            if self.process.returncode in (-signal.SIGTERM, -signal.SIGINT):
                logger.info(f"[{self.camera_id}] Gravação interrompida pelo sistema")
                return

            if self.process.returncode == 0:
                logger.info(f"[{self.camera_id}] Gravação concluída: {filename}")

                if local_path.exists():
                    file_size = local_path.stat().st_size
                    logger.info(
                        f"[{self.camera_id}] Arquivo criado: {filename} ({file_size / (1024*1024):.2f} MB)"
                    )

                    if file_size > 0:
                        upload_success = self.upload_to_s3(local_path, s3_key)

                        if upload_success:
                            logger.info(
                                f"[{self.camera_id}] Upload bem-sucedido, iniciando cleanup..."
                            )
                            self.cleanup_local_file(local_path)
                        else:
                            logger.warning(
                                f"[{self.camera_id}] Upload falhou! Arquivo mantido localmente: {local_path}"
                            )
                    else:
                        logger.error(
                            f"[{self.camera_id}] Arquivo está vazio (0 bytes): {local_path}"
                        )
                else:
                    logger.error(
                        f"[{self.camera_id}] Arquivo não foi criado: {local_path}"
                    )

            else:
                error_msg = stderr.decode("utf-8", errors="ignore")
                # Remove o banner do ffmpeg, mantém apenas a parte relevante com o erro
                banner_end = error_msg.find("\nInput #")
                relevant = error_msg[banner_end:] if banner_end != -1 else error_msg
                logger.error(
                    f"[{self.camera_id}] Erro no ffmpeg (código {self.process.returncode}):{relevant}"
                )

        except Exception as e:
            logger.error(f"[{self.camera_id}] Erro ao gravar chunk: {e}")
        finally:
            self.process = None

    def start(self):
        """Inicia o loop de gravação contínua"""
        self.running = True
        logger.info(f"[{self.camera_id}] Iniciando gravação contínua")

        while self.running:
            self.record_chunk()

            if self.running:
                time.sleep(1)

    def stop(self):
        """Para a gravação"""
        logger.info(f"[{self.camera_id}] Parando gravação...")
        self.running = False

        if self.process:
            try:
                self.process.terminate()
                self.process.wait(timeout=5)
            except:
                self.process.kill()


class MultiCameraRecorder:
    """Gerenciador de múltiplas câmeras"""

    def __init__(self):
        self.recorders: List[CameraRecorder] = []
        self.threads: List[threading.Thread] = []
        self.running = False
        self.s3_client = None

        # Configurar signal handlers
        signal.signal(signal.SIGINT, self.signal_handler)
        signal.signal(signal.SIGTERM, self.signal_handler)

    def signal_handler(self, signum, frame):
        """Handler para sinais de interrupção"""
        logger.info("=" * 60)
        logger.info("GRAVAÇÃO INTERROMPIDA MANUALMENTE (pkill / kill)")
        logger.info(f"Sinal recebido: {signal.Signals(signum).name} ({signum})")
        logger.info("=" * 60)
        self.stop()
        sys.exit(0)  # código 0 = parada intencional, o wrapper não reinicia

    def setup_cameras(self):
        """Configura recorders para todas as câmeras"""
        if not S3_BUCKET:
            raise ValueError("S3_BUCKET não especificado nas configurações globais")

        if not CAMERAS:
            raise ValueError("Nenhuma câmera especificada nas configurações globais")

        # Criar cliente S3 uma vez para todas as câmeras
        logger.info("=" * 60)
        logger.info("Configurando cliente AWS S3...")
        logger.info("=" * 60)
        self.s3_client = create_s3_client()
        logger.info("=" * 60)

        for camera in CAMERAS:
            camera_id = camera.get("id")
            rtsp_url = camera.get("rtsp_url")

            if not camera_id or not rtsp_url:
                logger.warning(f"Câmera ignorada - faltam id ou rtsp_url: {camera}")
                continue

            recorder = CameraRecorder(
                camera_id=camera_id,
                rtsp_url=rtsp_url,
                s3_client=self.s3_client,
                s3_bucket=S3_BUCKET,
                s3_prefix=S3_PREFIX,
                local_buffer_dir=LOCAL_BUFFER_DIR,
            )

            self.recorders.append(recorder)
            logger.info(f"Câmera configurada: {camera_id}")

    def start(self):
        """Inicia gravação de todas as câmeras"""
        if not self.recorders:
            self.setup_cameras()

        self.running = True
        logger.info(f"Iniciando gravação de {len(self.recorders)} câmeras...")

        # Criar e iniciar thread para cada câmera
        for recorder in self.recorders:
            thread = threading.Thread(target=recorder.start, daemon=True)
            thread.start()
            self.threads.append(thread)

        # Aguardar threads (elas rodam indefinidamente até stop())
        try:
            while self.running:
                time.sleep(1)
        except KeyboardInterrupt:
            self.stop()

    def stop(self):
        """Para todas as gravações"""
        logger.info("Parando todas as gravações...")
        self.running = False

        for recorder in self.recorders:
            recorder.stop()

        # Aguardar todas as threads finalizarem
        for thread in self.threads:
            thread.join(timeout=10)

        logger.info("Todas as gravações foram paradas")


def main():
    """Função principal"""
    logger.info("=" * 60)
    logger.info("RTSP to S3 Recorder - Iniciando")
    logger.info("=" * 60)
    logger.info(f"S3 Bucket: {S3_BUCKET}")
    logger.info(f"S3 Prefix: {S3_PREFIX if S3_PREFIX else '(raiz)'}")
    logger.info(f"Buffer Local: {LOCAL_BUFFER_DIR}")
    logger.info(f"Total de Câmeras: {len(CAMERAS)}")
    logger.info("=" * 60)

    # Criar e iniciar gravador
    multi_recorder = MultiCameraRecorder()
    multi_recorder.start()


if __name__ == "__main__":
    main()
