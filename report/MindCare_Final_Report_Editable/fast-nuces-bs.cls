% fast-nuces-bs.cls
% FAST-NUCES BS Final Year Project thesis class (official template skeleton)
% Preserves fonts, margins, and structure per FAST-NUCES guidelines.
\NeedsTeXFormat{LaTeX2e}
\ProvidesClass{fast-nuces-bs}[2026/12/02 v1.0 FAST-NUCES BS FYP class]

\RequirePackage{xkeyval}
\DeclareOptionX{draft}{\PassOptionsToClass{draft}{report}}
\DeclareOptionX{final}{\PassOptionsToClass{final}{report}}
\ExecuteOptions{final}
\ProcessOptionsX\relax

\LoadClass[12pt,a4paper,oneside]{report}

% --- Core packages ---
\RequirePackage[utf8]{inputenc}
\RequirePackage[T1]{fontenc}
\RequirePackage{lmodern}
\RequirePackage{microtype}
\RequirePackage{graphicx}
\RequirePackage{geometry}
\RequirePackage{setspace}
\RequirePackage{titlesec}
\RequirePackage{tocloft}
\RequirePackage{fancyhdr}
\RequirePackage{booktabs}
\RequirePackage{amsmath,amssymb}
\RequirePackage{tikz}
\usetikzlibrary{arrows.meta,shapes.geometric,positioning,calc,fit,backgrounds}

% tikz-uml is an external LaTeX package; it must be installed in the local
% TeX distribution. We load it here so UML-style diagrams compile.
\RequirePackage{tikz-uml}

% --- Page geometry ---
\geometry{top=2.54cm,bottom=2.54cm,left=3.17cm,right=2.54cm}

% --- Line spacing (1.5 lines for body text) ---
\renewcommand{\baselinestretch}{1.5}

% --- Section formatting ---
\titleformat{\chapter}
  {\normalfont\huge\bfseries}{\thechapter}{20pt}{\Huge}
\titleformat{\section}
  {\normalfont\large\bfseries}{\thesection}{1em}{}
\titleformat{\subsection}
  {\normalfont\normalsize\bfseries}{\thesubsection}{1em}{}

% --- Header/footer ---
\pagestyle{fancy}
\fancyhf{}
\fancyhead[C]{\leftmark}
\fancyfoot[C]{\thepage}
\renewcommand{\headrulewidth}{0.4pt}

% --- Titlepage helpers ---
\newcommand{\university}[1]{\gdef\@university{#1}}
\newcommand{\department}[1]{\gdef\@department{#1}}
\newcommand{\degree}[1]{\gdef\@degree{#1}}
\newcommand{\projecttitle}[1]{\gdef\@projecttitle{#1}}
\newcommand{\authors}[1]{\gdef\@authors{#1}}
\newcommand{\supervisor}[1]{\gdef\@supervisor{#1}}
\newcommand{\sessionyear}[1]{\gdef\@sessionyear{#1}}

\newcommand{\maketitlepage}{%
  \begin{titlepage}
    \begin{center}
      \vspace*{1cm}
      {\large\bfseries \@university}\\[0.4cm]
      {\normalsize \@department}\\[0.2cm]
      {\normalsize \@degree}\\[1.5cm]
      \rule{\textwidth}{1.5pt}\\[0.5cm]
      {\LARGE\bfseries \@projecttitle\par}\vspace{0.5cm}
      {\normalsize Final Year Project Report}\\[0.3cm]
      \rule{\textwidth}{1.5pt}\\[1.5cm]
      {\normalsize Submitted by: \@authors\par}\vspace{0.4cm}
      {\normalsize Supervisor: \@supervisor\par}\vspace{0.4cm}
      {\normalsize Session: \@sessionyear\par}\vspace{1.5cm}
      {\normalsize \today}
    \end{center}
  \end{titlepage}
}

\endinput
