# ============================================================
# PROJETO 7 - ASSISTENTE DE TRIAGEM CLINICA (ACADEMICO)
# Interface Tkinter | SQLite | Scikit-learn | PyTorch
# Dados sinteticos: nao utilizar em atendimento real.
# ============================================================
import tkinter as tk
from tkinter import ttk, messagebox
from pathlib import Path
from datetime import datetime
import pandas as pd
import torch
import joblib

from database import (init_db, gerar_dados_treino, salvar_triagem,
                      carregar, carregar_historico)


class AppTriagem(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Projeto 7 | Assistente de Triagem Clínica")
        self.geometry("1180x820")
        self.minsize(980, 700)
        self.configure(bg="#F3F6FA")
        self.C = {
            "navy": "#142D4E", "navy2": "#1D416B", "teal": "#148A78",
            "teal_dark": "#0E6F60", "bg": "#F3F6FA", "white": "#FFFFFF",
            "text": "#243447", "muted": "#718096", "line": "#E1E8F0",
            "red": "#B83A4B", "amber": "#B7791F", "green": "#16836B",
            "pale": "#EAF1F7"
        }
        self.base = Path(__file__).resolve().parent
        self.models_dir = self.base / "models"
        self.m_esp = self.m_urg = self.nn_esp = self.nn_urg = None
        self.le_esp = self.le_urg = None
        self._style()
        try:
            init_db()
        except Exception as exc:
            messagebox.showerror("Banco de dados", str(exc))
        self._layout()
        self._load_models()
        self.show_page("Início")
        self.refresh_stats()

    def _style(self):
        s = ttk.Style(self)
        s.theme_use("clam")
        s.configure("TEntry", padding=9, fieldbackground="#F8FAFC", bordercolor=self.C["line"])
        s.configure("Treeview", rowheight=30, font=("Segoe UI", 9), background="white", fieldbackground="white")
        s.configure("Treeview.Heading", font=("Segoe UI", 9, "bold"), background="#EAF1F7", foreground=self.C["navy"])
        s.configure("TCombobox", padding=7)

    def _layout(self):
        C = self.C
        self.sidebar = tk.Frame(self, bg=C["navy"], width=220)
        self.sidebar.pack(side="left", fill="y")
        self.sidebar.pack_propagate(False)
        tk.Label(self.sidebar, text="✚  PROJETO 7", bg=C["navy"], fg="white",
                 font=("Segoe UI", 17, "bold")).pack(anchor="w", padx=22, pady=(28, 3))
        tk.Label(self.sidebar, text="ASSISTENTE DE TRIAGEM", bg=C["navy"], fg="#B8CBE0",
                 font=("Segoe UI", 8, "bold")).pack(anchor="w", padx=24, pady=(0, 30))
        self.nav_buttons = {}
        for label, icon in [("Início", "⌂"), ("Nova simulação", "＋"), ("Treinamento", "⚙"),
                            ("Histórico", "▤"), ("Desempenho", "▥"), ("Sobre o projeto", "ⓘ")]:
            b = tk.Button(self.sidebar, text=f"  {icon}   {label}", anchor="w", bd=0,
                          padx=18, pady=13, cursor="hand2", bg=C["navy"], fg="#DCE7F2",
                          activebackground=C["navy2"], activeforeground="white",
                          font=("Segoe UI", 10, "bold"), command=lambda p=label: self.show_page(p))
            b.pack(fill="x", padx=10, pady=2)
            self.nav_buttons[label] = b
        tk.Frame(self.sidebar, bg="#36516F", height=1).pack(fill="x", padx=18, pady=(25, 14))
        tk.Label(self.sidebar, text="PROJETO DE CONCLUSÃO DE CURSO\nSENAC-RS", font=("Segoe UI", 8, "bold"), bg="#142F50",
                 fg="#B8C7D9", justify="center",anchor="center", wraplength=185).pack(fill="x", padx=5, pady=10)

        self.main = tk.Frame(self, bg=C["bg"])
        self.main.pack(side="left", fill="both", expand=True)
        top = tk.Frame(self.main, bg="white", height=66, highlightbackground=C["line"], highlightthickness=1)
        top.pack(fill="x")
        top.pack_propagate(False)
        self.page_title = tk.Label(top, text="Visão geral", bg="white", fg=C["navy"],
                                   font=("Segoe UI", 16, "bold"))
        self.page_title.pack(side="left", padx=26, pady=18)
        tk.Label(top, text="PROTÓTIPO • NÃO CLÍNICO", bg="white", fg=C["red"],
                 font=("Segoe UI", 8, "bold")).pack(side="right", padx=25)
        self.body = tk.Frame(self.main, bg=C["bg"], padx=26, pady=22)
        self.body.pack(fill="both", expand=True)
        footer = tk.Label(self.main, text="Projeto de Conclusão de Curso — SENAC-RS | Protótipo experimental, não validado clinicamente.",
                          bg="#E8EEF4", fg=C["red"], font=("Segoe UI", 8, "bold"), pady=8)
        footer.pack(fill="x", side="bottom")

    def _clear(self):
        for w in self.body.winfo_children(): w.destroy()

    def _card(self, parent, title, value, detail, accent):
        f = tk.Frame(parent, bg="white", highlightbackground=self.C["line"], highlightthickness=1, padx=17, pady=15)
        tk.Frame(f, bg=accent, width=4).pack(side="left", fill="y", padx=(0, 13))
        inner = tk.Frame(f, bg="white"); inner.pack(side="left", fill="both", expand=True)
        tk.Label(inner, text=title.upper(), bg="white", fg=self.C["muted"], font=("Segoe UI", 8, "bold")).pack(anchor="w")
        tk.Label(inner, text=value, bg="white", fg=self.C["navy"], font=("Segoe UI", 22, "bold")).pack(anchor="w", pady=3)
        tk.Label(inner, text=detail, bg="white", fg=self.C["muted"], font=("Segoe UI", 8)).pack(anchor="w")
        return f

    def _section(self, parent, title, subtitle=None):
        tk.Label(parent, text=title, bg=self.C["bg"], fg=self.C["navy"],
                 font=("Segoe UI", 13, "bold")).pack(anchor="w", pady=(0, 4))
        if subtitle:
            tk.Label(parent, text=subtitle, bg=self.C["bg"], fg=self.C["muted"],
                     font=("Segoe UI", 9)).pack(anchor="w", pady=(0, 13))

    def show_page(self, page):
        self.current_page = page
        self._clear()
        self.page_title.config(text={"Início":"Visão geral", "Nova simulação":"Nova simulação",
            "Treinamento":"Gerenciamento dos modelos", "Histórico":"Histórico de simulações",
            "Desempenho":"Desempenho e avaliação", "Sobre o projeto":"Sobre o projeto"}[page])
        for name, b in self.nav_buttons.items():
            b.configure(bg=self.C["navy2"] if name == page else self.C["navy"],
                        fg="white" if name == page else "#DCE7F2")
        if page == "Início": self._page_home()
        elif page == "Nova simulação": self._page_simulation()
        elif page == "Treinamento": self._page_training()
        elif page == "Histórico": self._page_history()
        elif page == "Desempenho": self._page_performance()
        else: self._page_about()

    def refresh_stats(self):
        try:
            hist = carregar_historico()
            dados = carregar()
            self.total_triagens = len(hist)
            self.total_dados = len(dados)
        except Exception:
            self.total_triagens = self.total_dados = 0

    def _page_home(self):
        C=self.C; self.refresh_stats()
        self._section(self.body, "Painel de controle", "Resumo do ambiente experimental e acesso rápido às principais funções.")
        cards=tk.Frame(self.body,bg=C["bg"]); cards.pack(fill="x",pady=(4,20))
        items=[("Simulações registradas",str(self.total_triagens),"Histórico salvo no SQLite",C["teal"]),
               ("Registros de treinamento",str(self.total_dados),"Base sintética disponível",C["navy2"]),
               ("Regressão Logística","Pronto" if self.m_urg is not None else "Pendente","Classificador Scikit-learn",C["amber"]),
               ("Rede Neural MLP","Pronta" if self.nn_urg is not None else "Pendente","Modelo PyTorch",C["green"])]
        for i,(t,v,d,a) in enumerate(items):
            c=self._card(cards,t,v,d,a); c.grid(row=0,column=i,sticky="nsew",padx=(0 if i==0 else 9,0)); cards.columnconfigure(i,weight=1)
        panel=tk.Frame(self.body,bg="white",highlightbackground=C["line"],highlightthickness=1,padx=22,pady=20); panel.pack(fill="x",pady=(0,15))
        tk.Label(panel,text="Bem-vinda ao Assistente de Triagem Clínica",bg="white",fg=C["navy"],font=("Segoe UI",16,"bold")).pack(anchor="w")
        tk.Label(panel,text="Protótipo acadêmico para demonstrar classificação experimental com aprendizado de máquina.",bg="white",fg=C["muted"],font=("Segoe UI",10)).pack(anchor="w",pady=(5,16))
        row=tk.Frame(panel,bg="white"); row.pack(anchor="w")
        self._action(row,"＋  Nova simulação",lambda:self.show_page("Nova simulação"),C["teal"])
        self._action(row,"⚙  Treinar modelos",lambda:self.show_page("Treinamento"),C["navy2"])
        self._action(row,"▤  Ver histórico",lambda:self.show_page("Histórico"),"#52677D")
        warn=tk.Frame(self.body,bg="#FFF7E8",highlightbackground="#F1D9A8",highlightthickness=1,padx=16,pady=13); warn.pack(fill="x")
        tk.Label(warn,text="⚠  IMPORTANTE",bg="#FFF7E8",fg=C["amber"],font=("Segoe UI",9,"bold")).pack(anchor="w")
        tk.Label(warn,text="Os rótulos foram gerados por regras artificiais. As previsões e métricas servem apenas para fins didáticos; não representam validação clínica.",bg="#FFF7E8",fg="#79551B",wraplength=850,justify="left",font=("Segoe UI",9)).pack(anchor="w",pady=(4,0))

    def _action(self,parent,text,command,color):
        return tk.Button(parent,text=text,command=command,bg=color,fg="white",activebackground=color,
                         activeforeground="white",bd=0,padx=16,pady=11,cursor="hand2",font=("Segoe UI",9,"bold")) .pack(side="left",padx=(0,9))

    def _page_simulation(self):
        C=self.C; self._section(self.body,"Dados para simulação","Informe os cinco atributos utilizados pelos classificadores.")
        card=tk.Frame(self.body,bg="white",highlightbackground=C["line"],highlightthickness=1,padx=22,pady=20); card.pack(fill="x")
        self.entries={}
        fields=[("Idade (anos)","idade","Ex.: 25"),("Temperatura (°C)","temp","Ex.: 37,0"),
                ("Pressão alta (0 = não / 1 = sim)","pa","0 ou 1"),("Intensidade da dor (1 a 10)","dor","1 a 10"),
                ("Falta de ar (0 = não / 1 = sim)","ar","0 ou 1")]
        for i,(label,key,hint) in enumerate(fields):
            r,c=divmod(i,2); box=tk.Frame(card,bg="white"); box.grid(row=r,column=c,sticky="ew",padx=(0,24),pady=10)
            tk.Label(box,text=label,bg="white",fg=C["text"],font=("Segoe UI",9,"bold")).pack(anchor="w",pady=(0,5))
            e=ttk.Entry(box,font=("Segoe UI",10)); e.pack(fill="x"); e.insert(0,""); self.entries[key]=e
            tk.Label(box,text=hint,bg="white",fg=C["muted"],font=("Segoe UI",8)).pack(anchor="w",pady=(3,0))
            card.columnconfigure(c,weight=1)
        tk.Button(self.body,text="✚  REALIZAR SIMULAÇÃO",command=self._triage,bg=C["teal"],fg="white",bd=0,
                  padx=24,pady=13,font=("Segoe UI",10,"bold"),cursor="hand2").pack(pady=17)
        self.result_frame=tk.Frame(self.body,bg="#EAF1F7",highlightbackground=C["line"],highlightthickness=1,padx=18,pady=16); self.result_frame.pack(fill="x")
        self.result_label=tk.Label(self.result_frame,text="Aguardando dados para simulação",bg="#EAF1F7",fg=C["navy"],font=("Segoe UI",15,"bold")); self.result_label.pack(anchor="w")
        self.detail_label=tk.Label(self.result_frame,text="Os resultados aparecerão aqui após a execução dos modelos.",bg="#EAF1F7",fg=C["muted"],font=("Segoe UI",9)); self.detail_label.pack(anchor="w",pady=(7,0))

    def _page_training(self):
        C=self.C; self._section(self.body,"Gerenciamento dos modelos","Gere a base sintética e treine os dois algoritmos utilizados no projeto.")
        for title,desc,button,cmd in [
            ("01  Base de treinamento","Gera 500 registros sintéticos no banco SQLite.","Gerar dados de treinamento",self._generate),
            ("02  Machine Learning","Treina dois classificadores de Regressão Logística: urgência e especialidade.","Treinar Regressão Logística",self._train_ml),
            ("03  Rede Neural MLP","Treina duas redes neurais com PyTorch e salva os pesos para reutilização.","Treinar Rede Neural",self._train_nn)]:
            f=tk.Frame(self.body,bg="white",highlightbackground=C["line"],highlightthickness=1,padx=20,pady=17); f.pack(fill="x",pady=7)
            tk.Label(f,text=title,bg="white",fg=C["navy"],font=("Segoe UI",12,"bold")).pack(anchor="w")
            tk.Label(f,text=desc,bg="white",fg=C["muted"],font=("Segoe UI",9)).pack(anchor="w",pady=(5,12))
            tk.Button(f,text=button,command=cmd,bg=C["navy2"],fg="white",bd=0,padx=15,pady=9,font=("Segoe UI",9,"bold")).pack(anchor="w")
        self.train_status=tk.Label(self.body,text=self._model_status(),bg=C["bg"],fg=C["muted"],font=("Segoe UI",9)); self.train_status.pack(anchor="w",pady=12)

    def _page_history(self):
        C=self.C; self._section(self.body,"Registros persistidos","As simulações são recuperadas diretamente do banco SQLite.")
        wrap=tk.Frame(self.body,bg="white",highlightbackground=C["line"],highlightthickness=1,padx=10,pady=10); wrap.pack(fill="both",expand=True)
        cols=("id","data_hora","idade","temperatura","dor_intensity","falta_ar","especialidade","urgencia")
        tree=ttk.Treeview(wrap,columns=cols,show="headings")
        names={"id":"ID","data_hora":"Data e hora","idade":"Idade","temperatura":"Temp. °C","dor_intensity":"Dor","falta_ar":"Falta de ar","especialidade":"Especialidade","urgencia":"Urgência"}
        widths={"id":45,"data_hora":145,"idade":55,"temperatura":75,"dor_intensity":55,"falta_ar":80,"especialidade":175,"urgencia":85}
        for col in cols: tree.heading(col,text=names[col]); tree.column(col,width=widths[col],anchor="center")
        sb=ttk.Scrollbar(wrap,orient="vertical",command=tree.yview); tree.configure(yscrollcommand=sb.set)
        tree.pack(side="left",fill="both",expand=True); sb.pack(side="right",fill="y")
        try:
            df=carregar_historico()
            for _,r in df.iterrows(): tree.insert("","end",values=tuple(r.get(c,"") for c in cols))
            if df.empty: tree.insert("","end",values=("—","Sem registros","—","—","—","—","—","—"))
        except Exception as exc: messagebox.showerror("Histórico",str(exc))

    def _page_performance(self):
        C=self.C; self._section(self.body,"Avaliação dos modelos","Consulte as métricas impressas no terminal durante o treinamento.")
        box=tk.Frame(self.body,bg="white",highlightbackground=C["line"],highlightthickness=1,padx=20,pady=20); box.pack(fill="x")
        tk.Label(box,text="O que é avaliado",bg="white",fg=C["navy"],font=("Segoe UI",12,"bold")).pack(anchor="w")
        for t in ["Acurácia: proporção de previsões corretas no conjunto de teste.",
                  "Relatório de classificação: precisão, recall e F1-score por classe.",
                  "Matriz de confusão: comparação entre classes reais e previstas."]:
            tk.Label(box,text="•  "+t,bg="white",fg=C["text"],font=("Segoe UI",9),wraplength=850,justify="left").pack(anchor="w",pady=6)
        note=tk.Frame(self.body,bg="#FFF7E8",highlightbackground="#F1D9A8",highlightthickness=1,padx=16,pady=14); note.pack(fill="x",pady=14)
        tk.Label(note,text="Interpretação responsável",bg="#FFF7E8",fg=C["amber"],font=("Segoe UI",10,"bold")).pack(anchor="w")
        tk.Label(note,text="Como os dados e rótulos são sintéticos, métricas elevadas indicam que o algoritmo aprendeu as regras artificiais da base. Não são evidência de desempenho em pacientes reais. Esta versão não inventa nem exibe percentuais sem avaliação registrada.",bg="#FFF7E8",fg="#79551B",wraplength=850,justify="left",font=("Segoe UI",9)).pack(anchor="w",pady=(5,0))
        self._action(box,"Treinar Regressão Logística",self._train_ml,C["navy2"])
        self._action(box,"Treinar Rede Neural",self._train_nn,C["teal"])

    def _page_about(self):
        C=self.C; self._section(self.body,"Sobre o Projeto 7","Descrição técnica e limites de uso do protótipo.")
        rows=[("Objetivo","Demonstrar uma aplicação acadêmica de classificação experimental de urgência e especialidade."),
              ("Interface","Python com Tkinter e ttk."),("Machine Learning","Regressão Logística multiclasse com padronização StandardScaler."),
              ("Rede Neural","MLP com PyTorch, camadas densas, ReLU e CrossEntropyLoss."),
              ("Persistência","SQLite para dados sintéticos e histórico; arquivos joblib e pesos PyTorch para modelos."),
              ("Entradas","Idade, temperatura, pressão alta, intensidade da dor e falta de ar."),
              ("Limitação","Dados artificiais e regras simplificadas. Não é dispositivo médico e não deve orientar diagnóstico, prioridade ou tratamento.")]
        for title,desc in rows:
            f=tk.Frame(self.body,bg="white",highlightbackground=C["line"],highlightthickness=1,padx=16,pady=12); f.pack(fill="x",pady=4)
            tk.Label(f,text=title,bg="white",fg=C["navy"],font=("Segoe UI",9,"bold"),width=18,anchor="w").pack(side="left")
            tk.Label(f,text=desc,bg="white",fg=C["text"],font=("Segoe UI",9),wraplength=720,justify="left").pack(side="left",fill="x",expand=True)

    def _model_status(self):
        return f"Status: Regressão Logística {'carregada' if self.m_urg is not None else 'não carregada'}  |  MLP {'carregada' if self.nn_urg is not None else 'não carregada'}"

    def _refresh_training_status(self):
        """Atualiza o status somente se o rótulo da página de treinamento existir."""
        widget = getattr(self, "train_status", None)
        if widget is None:
            return
        try:
            if widget.winfo_exists():
                widget.configure(text=self._model_status())
        except tk.TclError:
            # A página pode ter sido reconstruída durante a navegação.
            # O treinamento já foi concluído; não tentamos atualizar widget destruído.
            self.train_status = None

    def _load_models(self):
        try:
            p=self.models_dir
            ml=[p/"ml_triagem_esp.joblib",p/"ml_triagem_urg.joblib",p/"encoder_esp.joblib",p/"encoder_urg.joblib"]
            if all(x.exists() for x in ml):
                self.m_esp,self.m_urg,self.le_esp,self.le_urg=[joblib.load(x) for x in ml]
            nn=[p/"mlp_especialidade.pth",p/"mlp_urgencia.pth",p/"encoder_mlp_esp.joblib",p/"encoder_mlp_urg.joblib"]
            if all(x.exists() for x in nn):
                from nn_model import MLPTriagem
                le_e,le_u=joblib.load(nn[2]),joblib.load(nn[3])
                self.nn_esp=MLPTriagem(5,len(le_e.classes_),[0]*5,[1]*5)
                self.nn_urg=MLPTriagem(5,len(le_u.classes_),[0]*5,[1]*5)
                self.nn_esp.load_state_dict(torch.load(nn[0],map_location="cpu"))
                self.nn_urg.load_state_dict(torch.load(nn[1],map_location="cpu"))
                self.nn_esp.eval(); self.nn_urg.eval()
                if self.le_esp is None: self.le_esp=le_e
                if self.le_urg is None: self.le_urg=le_u
        except Exception as exc:
            messagebox.showwarning("Recuperação dos modelos",f"Não foi possível carregar todos os modelos:\n{exc}")

    def _generate(self):
        try:
            n=gerar_dados_treino(); self.refresh_stats(); self.show_page("Treinamento")
            messagebox.showinfo("Base de treinamento",f"Operação concluída. Registros disponíveis: {n}.")
        except Exception as exc: messagebox.showerror("Erro ao gerar dados",str(exc))

    def _train_ml(self):
        try:
            from ml_model import treinar
            df=carregar()
            if df.empty: raise ValueError("Gere os dados de treinamento primeiro.")
            self.m_esp,self.m_urg,self.le_esp,self.le_urg=treinar(df)
            self._refresh_training_status()
            self.refresh_stats(); messagebox.showinfo("Treinamento concluído","Regressão Logística treinada e salva. Consulte as métricas no terminal.")
        except Exception as exc: messagebox.showerror("Erro no treinamento",str(exc))

    def _train_nn(self):
        try:
            from nn_model import treinar
            from sklearn.preprocessing import LabelEncoder
            df=carregar()
            if df.empty: raise ValueError("Gere os dados de treinamento primeiro.")
            cols=["idade","temperatura","pressao_alta","dor_intensity","falta_ar"]
            X=df[cols].copy(); le_e=LabelEncoder(); le_u=LabelEncoder()
            y_e=le_e.fit_transform(df["especialidade"]); y_u=le_u.fit_transform(df["urgencia"])
            self.nn_esp=treinar(X,y_e,len(le_e.classes_)); self.nn_urg=treinar(X,y_u,len(le_u.classes_))
            self.le_esp,self.le_urg=le_e,le_u; self.models_dir.mkdir(exist_ok=True)
            torch.save(self.nn_esp.state_dict(),self.models_dir/"mlp_especialidade.pth")
            torch.save(self.nn_urg.state_dict(),self.models_dir/"mlp_urgencia.pth")
            joblib.dump(le_e,self.models_dir/"encoder_mlp_esp.joblib"); joblib.dump(le_u,self.models_dir/"encoder_mlp_urg.joblib")
            self._refresh_training_status(); self.refresh_stats()
            messagebox.showinfo("Treinamento concluído","Rede Neural MLP treinada e salva. Consulte as métricas no terminal.")
        except Exception as exc: messagebox.showerror("Erro no treinamento",str(exc))

    def _triage(self):
        if self.m_urg is None and self.nn_urg is None:
            messagebox.showwarning("Modelos indisponíveis","Treine pelo menos um modelo antes de simular."); return
        try:
            d=self.entries
            age=int(d["idade"].get()); temp=float(d["temp"].get().replace(",",".")); pa=int(d["pa"].get()); pain=int(d["dor"].get()); breath=int(d["ar"].get())
            if not 0<=age<=120: raise ValueError("Idade deve estar entre 0 e 120.")
            if not 30<=temp<=45: raise ValueError("Temperatura deve estar entre 30 e 45 °C.")
            if pa not in (0,1) or breath not in (0,1): raise ValueError("Pressão alta e falta de ar devem ser 0 ou 1.")
            if not 1<=pain<=10: raise ValueError("Dor deve estar entre 1 e 10.")
        except ValueError as exc: messagebox.showerror("Verifique os dados",str(exc)); return
        values=[age,temp,pa,pain,breath]; X=pd.DataFrame([values],columns=["idade","temperatura","pressao_alta","dor_intensity","falta_ar"])
        esp_ml=urg_ml=esp_nn=urg_nn=None
        try:
            if self.m_urg is not None:
                urg_ml=self.le_urg.inverse_transform(self.m_urg.predict(X))[0]
                esp_ml=self.le_esp.inverse_transform(self.m_esp.predict(X))[0] if self.m_esp is not None else None
            if self.nn_urg is not None:
                with torch.inference_mode():
                    urg_nn=self.le_urg.inverse_transform([self.nn_urg(torch.tensor(X.values,dtype=torch.float32)).argmax(1).item()])[0]
                    esp_nn=self.le_esp.inverse_transform([self.nn_esp(torch.tensor(X.values,dtype=torch.float32)).argmax(1).item()])[0] if self.nn_esp is not None else None
        except Exception as exc: messagebox.showerror("Erro na previsão",str(exc)); return
        urgency=urg_ml if urg_ml is not None else urg_nn; specialty=esp_ml if esp_ml is not None else esp_nn
        now=datetime.now()
        try: salvar_triagem(tuple(values)+(specialty,urgency,now.isoformat()))
        except Exception as exc: messagebox.showerror("Erro ao salvar",str(exc)); return
        norm=str(urgency).lower(); color=self.C["red"] if norm=="alta" else self.C["amber"] if norm in ("media","média") else self.C["green"]
        self.result_label.config(text=f"URGÊNCIA PREVISTA: {str(urgency).upper()}",fg=color)
        comparison=f"Especialidade: {specialty or 'não disponível'}  •  {now:%d/%m/%Y %H:%M}"
        if urg_ml is not None and urg_nn is not None:
            comparison+=f"\nRegressão Logística: {esp_ml} / {urg_ml}   |   MLP: {esp_nn} / {urg_nn}"
            comparison+="\nModelos concordaram." if str(urg_ml).lower()==str(urg_nn).lower() else "\nAtenção: modelos divergiram na urgência."
        self.detail_label.config(text=comparison)
        self.refresh_stats()
        if breath==1: messagebox.showwarning("Aviso de segurança","Falta de ar foi informada. Este protótipo acadêmico não orienta atendimento. Procure avaliação profissional conforme a situação.")
        messagebox.showinfo("Simulação registrada","Resultado salvo no histórico do banco SQLite.")


if __name__ == "__main__":
    AppTriagem().mainloop()
